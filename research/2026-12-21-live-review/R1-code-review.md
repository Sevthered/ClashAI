# R1 — Code review of the live player (correctness)

Scope: `pipeline/live/` (perception, agent, opp_plays, spells, record, capture, control, scrcpy_link, hud,
devices/mi9se_720x1280.yaml) and `pipeline/tests/test_live_*.py`. That includes the uncommitted diff in
`agent.py` (LEAD, BIG_DROP) and `test_live_opp_plays.py`. Branch `live-bridge-capture-control`, HEAD c4c70ae.

Evidence base: the code; the BuildABot reference in `models/buildabot/src/clashroyalebuildabot/`; replays of
the current classes against the six logged matches (`ranked{1..6}.jsonl`); a synthetic simulation of each failure
case; the training set `data/gen/xbow30_ft_ws80.npz`; one offline run (`rec_match1`, `--every 5`, finished with
17 plays over 146 frames and no exception). Unit tests: 47 pass.

How the log replays work: each logged decision's `reads` were fed, in order, to the current `TowerTracker`,
`LivePolicy.lead` or `ScreenOppPlays`. Times came from `t_sec` or `t_host`, as stated in each finding.

One fact underlies findings 2, 3 and 9. **`reads.t_sec` has 1-second resolution, and the loop decides every
0.5 s**, so about 45% of consecutive decisions share one `t_sec`. Timer steps between consecutive decisions in the
logs: match 6 has 280 of 1.0 s and 229 of 0.0 s; matches 1–5 show the same split. Any code that differentiates
or keys on `t_sec` between reads is wrong by a factor of 2, or does nothing, on alternate reads.

---

## 1. BLOCKER — BIG_DROP filter keeps a destroyed tower "alive" for the rest of the match (uncommitted change)
`pipeline/live/agent.py:78-84`. **VERIFIED** (replayed on match 1's real reads).

**What is wrong.** A drop of more than 1000 HP is taken only when the next reading agrees with it within 3%. Two
cases defeat that rule:
- The tower keeps falling. Each new reading is again more than 1000 below `cur` but more than 3% from
  `pending_low`, so it replaces `pending_low` and is never taken.
- The tower dies, so there is no next reading.

In both cases `cur` stays at the pre-drop value. The rubble rule tests `f` (from `cur`) against `rubble_frac`,
so it never fires either. Result: the tower reads alive at its old fraction until the match ends.

**Failure scenario, real.** Match 1, my left princess (index 1). Raw reads: `t=34: 2028`, `t=35: None`,
`t=36: 647`, then `None` from t=38 on (the tower was destroyed; the committed code logged 0.01, then 0.0).
Replaying the current tracker gives `frac[1] = 0.8, alive[1] = True` at every decision from t=36 to the end at
t=76. The policy sees a standing tower. `open_lanes` omits L, so opp_plays treats pocket deploys on that lane as
lost tracks.

**Synthetic case.** 3052, then 3 s with no reading, then 1900, 1700, …, 100, then None. Result: `frac 1.0,
alive True, pending_low 100`.

**Test passes for the wrong reason.** `test_tower_tracker_rejects_a_low_misread_and_still_calls_real_rubble`
models the real fall only as steps under 1000 with no unread gap, which is exactly the path that still works.

**Fix.** Take a pending big drop when the next reading is at or below it:
`v <= pl * (1 + BIG_DROP_AGREE)`. That is a continuing fall; the 276/2726 alternation still fails it, because 2726
resets `pending_low` through the `v <= cur` branch. Also let the rubble rule look at `pending_low`: if the tower is
unread for `rubble_s` and `pending_low / max < rubble_frac`, the tower is destroyed. Add the match-1 sequence as a
test.

## 2. MAJOR — `lead()` computes velocity from the 1-second timer: no lead on about half the reads, half the speed on the rest (uncommitted change)
`pipeline/live/agent.py:154-172`. **VERIFIED**.

**What is wrong.**
- `t = reads.t_sec`. Two reads in the same timer second give `t - p[0] = 0`, so they are excluded by
  `0 < t - p[0]`, and no lead is applied.
- When the second ticks over, the positions are 0.5 s apart in real time but `dt = 1.0`, so the velocity, and with
  it the lead, is halved.

**Evidence: replay of `lead()` on match 6's enemy detections.**

| Clock | Reads with enemies | Reads where a unit moved | Median shift |
|---|---|---|---|
| `t_sec` | 358 | 133 | 0.31 tiles |
| `t_host` | 358 | 241 | 0.57 tiles |

**Test passes for the wrong reason.** `test_lead_moves_an_enemy_along_its_velocity_and_caps_the_speed` feeds
`t_sec = 10.0, 10.5, 11.0`. A fractional timer value never occurs live.

**Fix.** Pass the host clock: `pol.lead(r, now)`, using `now` for both `prev_enemy` times and `dt`. Change the
test to use host times with a repeated `t_sec`.

## 3. MAJOR — opp_plays creates a duplicate track on every second read; body counts double and the wrong card is charged
`pipeline/live/opp_plays.py:142` (`if i in used or tr.last_t >= t: continue`). **VERIFIED** by simulation;
supported by the logs.

**What is wrong.** `t` is `t_sec`. The second read inside a timer second has the same `t` as the first, so every
track updated by the first read is skipped. Each detection then opens a new track, which becomes a body after
`CONFIRM_HITS` reads. Bodies of one unit born within `GROUP_S` are grouped, so `n_bodies` doubles.

**Simulation** (reads every 0.5 s; the timer clock is `floor`):

| Spawned | Charged with the timer clock | Charged with the host clock |
|---|---|---|
| 1 knight | `knight, 2 bodies`; 2 tracks stay open | `knight, 1` |
| 3 minions | **`minion_horde`, 6 bodies, cost 5** | `minions`, 3 bodies, cost 3 |

So the elixir estimate is off by 2 for a Minions play. Skeletons/Skeleton Army, Goblins/Goblin Gang and
Barbarians are exposed the same way.

**Log support.** Match 4 charged both `minion_horde` ×4 and `minions` ×3. Matches 4–6 charge 12–20 distinct
"opponent cards" per match.

**Fix.** Mark "updated this read" with a per-read counter (or the host clock), not `last_t >= t`. Better, give
`update()` a host timestamp for all track timing.

## 4. MAJOR — tile-centre snap moves every Tesla tap off the 2×2 lattice it was trained on (committed in c4c70ae)
`pipeline/live/agent.py:228-229`. Training labels: **VERIFIED**. On-device outcome: **SUSPECTED**.

**What is wrong.** The snap `x = (floor(x*18) + 0.5) / 18` assumes every card is placed on a tile centre. In the
training set, with `y_gate == 1`:
- `tesla` (card id 107): all 23,732 placements have `x*18 % 1 == 0.0` and `y*32 % 1 == 0.0`, which is a tile
  corner (a 2×2 building).
- The other seven cards, X-Bow included: all at `0.5`.

Under the `floor` grid (the checkpoint's `args.grid == "floor"`), a corner `(k, j)` is labelled with the half-cell
whose centre is `(k + 0.25, j + 0.25)`:
- Before c4c70ae, the tap landed 0.25 tile from the trained corner.
- Now it lands on `(k + 0.5, j + 0.5)`, the same distance from four corners. Which corner the game snaps to then
  depends on perspective error in `BoardWarp`, so Tesla placements can be a tile off in x, in y, or in both.

**Fix.** Snap per card footprint. For even-footprint buildings (Tesla, and Cannon or Bomb Tower if decks change),
snap to the nearest corner: `round(x*18) / 18`. Snap to the centre only for odd footprints. Alternatively, snap
only the cards whose training placements sit at `.5`.

## 5. MAJOR (spell log; no effect on play) — `SpellInference.reset()` does not clear `done_drops`; tower-spell events are dead from match 2 on
`pipeline/live/spells.py:117-124` (reset) and `:152` (`done_drops` created lazily with `getattr`). **VERIFIED**.

**What is wrong.** `done_drops` survives `reset()`. In the next match `t` starts near 0 again, so these two
expressions are negative:
- `t0 - d[0] <= ISOLATE_S`, which makes `prior` non-empty;
- `t - d[0] <= 10.0`, which means old entries are never pruned.

Every isolated tower drop is then classed as "a run of hits" until `t` passes the previous match's last drop time.

**Reproduction.**
- Fresh object, Fireball-sized drop of 158 at t=31: `[('tower','fireball')]`.
- After a match with a drop at t=171, then `reset()`, the same drop at t=31 gives `[]`, and
  `done_drops = [[], [(171.0,158.0),(31.0,158.0)], []]`.

**When it bites.** Any run with `--matches 0` or `--matches > 1`. The spell frames being collected for D8
validation then have no tower events after match 1.

**Fix.** Initialise `self.done_drops = [[], [], []]` in `reset()` and delete the `getattr`.

## 6. MINOR — units standing on a destroyed tower's tiles are deleted from every read
`pipeline/live/agent.py:358`. `perc.read(fr.image)` is called without `standing`, so
`perception.read_units` (`pipeline/live/perception.py:282`) uses the default `(True,)*6`. **VERIFIED** (by code).

**What is wrong.** BuildABot clears only standing towers (`blocked_tiles`: "once destroyed, units can walk over its
ruins"). Here, after a princess falls, every ground unit or building on its 3×3 ruins is dropped:
- an enemy Hog or Giant walking over my fallen tower's tiles into the king;
- my own units pushing over the enemy's ruins.

**Fix.** Pass the previous decision's alive flags: `perc.read(fr.image, standing=prev_alive)`. The towers are
updated after the read, so use last read's `alive`, starting all True.

## 7. MINOR — king max HP derived as princess × 4824/3052 is wrong for this account (Dagger Duchess-type tower troop)
`pipeline/live/agent.py:98-101`. **VERIFIED** from the logs.

**What is wrong.** My first reads in matches 1, 3 and 4 are princess `2534` and king `4824`, a ratio of 1.90, not
1.58. In matches 2, 5 and 6 my king was unread at the start, so its max was set to `2534 × 1.58 = 4005`.
- A later first king reading above 4005 (for example 4600) then becomes `max`, and an already damaged king reads
  1.0.
- A first reading below 4005 is scaled against the wrong max: 3800 reads 0.95 instead of 0.79.

**Fix.** Take the king's max from its own first reading when it shows the full value. Otherwise use a per-account
constant (in the device or deck yaml), not a princess ratio.

## 8. MINOR — no plausibility bound on HP reads; a 5-digit misread as the FIRST reading would fix `max` for the match
`pipeline/live/perception.py:233` and `agent.py:76-77`. **SUSPECTED** (the misreads are real; the bad first read
is not yet seen).

**What is wrong.** Match 6 read `23534` (t=210) and `7292` (t=286) on my left princess, and `3681` on the enemy
L princess (max 3052). These were ignored only because they were not first readings. Had one been first,
`max = 23534` and the tower reads about 10% all match.

**Fix.** Reject reads above a per-tower ceiling (for example princess > 4000, king > 7000) in `read_towers` or in
`TowerTracker.update`.

## 9. MINOR — the policy clock and the `past` ticks are 1-second quantised
`pipeline/live/agent.py:189-205`. **VERIFIED** (by code and logs).

**What is wrong.** `t_sec` is frozen for two decisions in a row, and `tick = round(t_sec*20)` gives a play and the
next decision the same tick. `_past` then sees a play "0 ticks ago" for up to 1 s. Training rows had exact ticks.
`own_fix` and `my_casts` inherit the same error of up to 1 s.

**Fix.** Keep a match clock: `t = t_sec_at_last_change + (now − host_at_last_change)`, capped at +1 s. Use it for
`tick`, `own_fix`, `lead`, opp_plays and spells. This also fixes findings 2 and 3 at the root.

## 10. MINOR — `own_fix` relabels enemy TROOPS as mine for 40 s near any of my plays of the same unit
`pipeline/live/agent.py:140-149`. **SUSPECTED** (not measurable: the logs record the relabelled side).

**What is wrong.** The rule was built for my X-Bow read as an enemy, but it covers every unit of my cards
(knight, archer, skeleton, electro_spirit). Those are common in enemy decks. An enemy Archers or Skeletons placed
within 2 tiles of where I dropped the same card in the last 40 s are turned into my units: they vanish from the
enemy view and from opp_plays' elixir count. Troops move off their deploy point within seconds, so the 40 s window
only makes sense for buildings.

**Fix.** Limit it to building units (`x_bow`, `tesla`), or use about 5 s for troops.

## 11. MINOR — the decision log records LED enemy positions, not measured ones
`pipeline/live/agent.py:381-383`. **VERIFIED** (by code).

**What is wrong.** `pol.lead(r)` moves `r.units` in place before `_jsonable(r)` writes `reads`. From now on,
offline replays of new logs (opp_replay.py, spell_replay.py, and the tower/spell analyses in this review) get
positions shifted by up to 2.1 tiles. `prev_enemy` keeps the measured positions, but the log does not.

**Fix.** Serialise `reads` before `lead`, or log the led units separately.

## 12. MINOR — card-reader memory is never reset between matches
`pipeline/live/perception.py:172,251-259`. **VERIFIED** (by code).

**What is wrong.** BuildABot's `CardDetector.reset()` ("Call reset between battles") has no counterpart:
`perc._last_cards` carries the last hand of match N into the opening deal of match N+1, which gives a 0.1 bonus to
the wrong cards. The `prev_hand` two-read check limits the damage.

**Fix.** Set `perc._last_cards = None` at match start (agent.py:371).

## 13. MINOR — saved frames cannot be joined exactly to decisions; FrameSaver dies silently on a reader error
`pipeline/live/agent.py:256-265`. **VERIFIED** (by code).

**What is wrong.**
- The file name is `time.monotonic()` at save time, not the frame's decode time, and carries no `fr.index`, while
  the log records `frame: fr.index`. The join is by time only, ±250 ms plus frame staleness.
- If `src.latest()` raises (the reader failed), the saver thread ends with no message. The main loop raises too,
  so this matters only for the saved-frame count.

**Fix.** Name files `f_{index:07d}_{ms}.jpg`, and catch and log in `_run`.

## 14. MINOR — Ctrl-C between touch DOWN and UP leaves a pointer pressed
`pipeline/live/control.py:107-110`. **SUSPECTED**.

**What is wrong.** `KeyboardInterrupt`, or a send error, during `sleep(hold_s)` sends DOWN with no UP. The server
is then killed with a finger down on a card or a cell. Whether Android cancels the gesture is not checked.

**Fix.** Send UP in a `try/finally` in `tap_frame`.

## 15. MINOR — offline loop differs from live after a play
`pipeline/live/agent.py:314-315`. **VERIFIED** (by code).

**What is wrong.** `run_offline` appends to `done` but does not reset `pol.prev_hand = None`. Live does, at
line 404. Offline can play again from the same hand read on the next frame, which live cannot. It also never calls
`spells.update`.

**Fix.** Mirror the live post-play state.

---

Checked and found sound:
- **Board frame.** Perception gives edge-frame feet (`foot_col/18`); BuildABot's `−0.5` is its centre convention.
- **Device yaml.** Every anchor equals BuildABot's `TILE_INIT`/`TILE_*` affine to 4 decimals.
- **`BoardWarp`.** Reduces to that affine.
- **BuildABot ports.** Tower/river masks, NMS on feet and ally naming match `unit_detector.py`.
- **Timer.** Monotonic in all six logs, overtime included (max t=286).
- **Taps.** All 253 logged plays were confirmed, and in no case did the card stay in its slot 0.8–3 s later.
- **JSON.** Every record serialises.
- **`ScrcpyLink.close`.** Kills the device server by scid.
