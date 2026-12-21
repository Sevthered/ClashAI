# R2: does the live player give the policy what it was trained on, and decide the way the simulator path does?

Date: 2026-12-21. Scope: branch `live-bridge-capture-control` with the uncommitted `pipeline/live/agent.py` diff.
Model: `models/gen_sweep_d256x4_s0.pt` (GenModel, feature_version 1, grid `floor`, data `data/gen/gen_35k_ws80.npz`,
wait-stride 80, no `--shift-ticks`, so shift 0 by default). Read-only review. No file other than this one was changed.

## What I ran (evidence base)

| Check | How | Result |
|---|---|---|
| Training rows built locally | `replay_resim.run(..., limit=12)` on `data/il_replay_1115` (RoyaleSim, `ROYALE_RUNTIME=unpinned-linux`), then `dataset_gen.replay_rows(wait_stride=80, shift 0, fv1)` | 1,531 rows (607 play rows), 7,057 unit tokens. The feature statistics are in the table below. |
| Label lattice of real plays | `il_replay_1115/actions/part-00000{0,1}.parquet`, `raw_x % 1000`, `raw_y % 1000` per card | Tesla: 6,429 of 6,429 plays on a tile **corner** (`%1000 = 0`). Every other card checked: on a tile **centre** (500, or 499 for half the swarm cards). |
| Live rows | 7 ranked logs `ranked{1..7}.jsonl` (2,265 decisions, 285 plays). One log record was rebuilt through `LivePolicy.board` → `to_tokens` → `GenPolicy.row`. | The row has the same layout as a training row: identities, forms and canonical deck order all match. |
| Simulator decision rate | `search_s0 --arms plain --opps gen --seeds 0:4 --gen models/gen_sweep_d256x4_s0.pt --record-plays`. Default deck, not xbow30. | 33 to 77 plays per match. Elixir at the decision has a mean of about 5.3. The rate is about 12% of decisions. Live: 12.5% of decisions, elixir at play read as 3.9 to 4.3 (int). |
| Board → pixel | `device_warp(mi9se_720x1280).board_to_frame` against BuildABot's tile formula | Within 0.1 px at 6 test points. |
| TowerTracker (uncommitted BIG_DROP) | `TowerTracker.update` on a scripted read sequence | Can freeze a tower and never mark it destroyed (finding 4). |

## 1. Policy inputs, training against live

Sources. Training: `pipeline/dataset_gen.py:272-365` → `pipeline/dataset.py:183-282` (`build_replay`) →
`pipeline/obs_contract.py:246-394` (`from_engine`) / `:675-699` (`to_tokens`). Frames come from
`pipeline/replay_resim.py:131-150` (`to_frame`), and `dataset._as_compact` (`dataset.py:77-83`) compacts the play frames.
Live: `pipeline/live/agent.py:175-232` (`board`, `decide`) and `pipeline/live/perception.py`.

| Input | Training (rows built locally) | Live | Verdict | Evidence (train · live) |
|---|---|---|---|---|
| Token `cls` | `vocab.engine_unit_id(name, max_hp)`. Card-specific body classes: `skeleton_army`, `goblin_gang`, `minion_horde`, `elixir_blob`, `ronin` were 6.6% of tokens in my sample. | BuildABot name → vocab key, then `_fold_evo`. It never emits those 5 classes: Skeleton Army bodies become `skeletons`, Goblin Gang becomes `goblins`/`spear_goblins`, Minion Horde becomes `minions`. | **Mismatch** (finding 5) | obs_contract.py:340, vocab.py:205-228 · agent.py:181, perception.py:180-188 |
| side mine/enemy/unknown | 0.475 / 0.525 / 0 | 0 or 1 from the detector channel, plus `own_fix`. Never -1. | Match | obs_contract.py:262,351 · agent.py:140-149, perception.py:321 |
| x, y | Engine position, board frame (me at the bottom) | BuildABot foot ÷ (18, 32), top-origin rows, which is the same frame. Enemies are then moved by `lead`. | Frame matches. Timing differs (finding 2). | obs_contract.py:226-229 · perception.py:322, agent.py:151-173 |
| How many units | 4.6 tokens per row on average (max 21): about 2.2 mine and 2.4 enemy | 1.8 to 3.7 per read. Enemy: 0.9 to 1.9 per read. | **Mismatch, suspected** (finding 3) | local rows · ranked logs |
| hp_frac / hp_known | True HP: mean 0.84, range 0 to 2.0, flag 1 | 1.0, flag 1 | Flag matches. The value is always "full HP" (finding 9). | obs_contract.py:351 · agent.py:182 |
| deploying, age | Always unknown (6-column frames, no history) | None, None | Match | replay_resim.py:136-139, dataset.py:82 · agent.py:182 |
| conf | 1.0 | 1.0 | Match | obs_contract.py:352 · agent.py:182 |
| is_spell / spell tokens | **0 always**: frames carry no `effects`, and `_as_compact` strips them | Only a detector class that maps to a spell: `giant_snowball`, seen 1 time in 2,265 reads | Match in practice (finding 10) | replay_resim.py:144, dataset.py:81 · agent.py:183-184 |
| Token order, truncation | `to_tokens`: |y-0.5| then -conf, 64 tokens. No training row reached 64. | Same function, `MAX_U` 64 | Match | obs_contract.py:682-689 · agent.py:206 |
| t_300 | tick·0.05/300. Tick 0 has 6.0 elixir, the same 1x / 2x / 3x schedule. | `180 - timer_left` in **whole seconds**, overtime clock 2:00 | Matches within 1 s. The tick 0 alignment checks out: live elixir turns 7→8 at t=5, the simulator at t=5.6. The clock is quantized (finding 6). | obs_contract.py:263-264, opp_elixir_count.py:41-44 · perception.py:215-222 |
| double / overtime | `_phase(t)`: 120 s / 180 s | Same `_phase` on the timer clock | Match | obs_contract.py:160 · agent.py:190 |
| my_elixir, exact flag | Exact float (mean 6.3), flag 1 | int + 0.5 (10 → 10), flag 1. An **unread elixir is fed as 0.5**. | Match in expectation. The unread case is a mismatch (finding 7). | replay_resim.py:145 · agent.py:194-195 |
| opp_elixir, known flag | **True** opponent elixir (mean 5.8), flag 1 | `LiveOppElixir` screen counter (start 6.0, the simulator's counter), flag 1. It runs high by the cost of spells it cannot see. | Flag matches. The value is an estimate, as in the simulator (`opp_elixir: counter`). | obs_contract.py:280, dataset_gen.py:336-339 (fv1: untouched) · agent.py:308/379 |
| hand one-hots (sc 7..42) | Zeroed. Hand decoded to card identities and pooled. | Same `GenPolicy.row` decode and zero | Match | dataset_gen.py:327-335,358 · agent.py:191,208, e1_eval.py:958-974 |
| next one-hot (sc 43..51) | Zeroed. The next card's identity comes from `next_deck_index`. | `reads.next_card`, or pad if not read | Match (pad sometimes) | dataset.py:91,231 · agent.py:192 |
| hand / next / deck identity and form | Card slug id plus the decked form. Deck sorted by id. | `slot_ident(XBOW30_ENGINE)`: Tesla evo, Knight hero, Archers evo, the dataset's ladder standard (2,766 of 2,791 sides) | Match. Checked on a rebuilt row. | dataset_gen.py:293-302,476 · agent.py:125-131, e1_eval.py:944-956 |
| tower hp frac / known / alive | hp/max_hp, known 1 for all 6, alive = hp > 0. A missing tower counts as (0, alive 0). | TowerTracker fractions. A king never read = 1.0. A princess never read = 1.0. Known 1. | Match in layout. The uncommitted BIG_DROP rule can freeze a tower (finding 4). | obs_contract.py:288-304 · agent.py:73-112,185-188 |
| Tower lanes | L = x < 0.5 in my frame | TOWER_BOXES order: my K, L (screen left), R, then the opponent's K, L, R | Match | obs_contract.py:300 · perception.py:40-41 |
| past: card, form, x, y, dt | My last 3 accepted plays strictly before the row tick. x, y = the real play point (a tile centre; a corner for Tesla). dt in seconds. | `self.done` = confirmed plays, (timer-second tick, slot, snapped tile centre). Filter `tk < t` on the **integer-second** tick. | Mostly matches. The play just made goes missing (finding 6), and Tesla's x, y are a tile centre, not a corner. | dataset.py:62-68,247 · agent.py:205-207,403 |

## 2. Decision rule, simulator (`search_s0.live_cfg`) against live

| Element | Simulator path | Live | Verdict | Evidence |
|---|---|---|---|---|
| Gate | p > tau, tau 0.35 (`TAU_PLAIN`) | p > `--tau` 0.35 | Match | search_s0.py:129,437-442 · agent.py:220,426 |
| Anti-stall | Off (`STALL_ELIXIR_LIVE = None`) | `stalled=False` | Match | e1_eval.py:64,332-338 · agent.py:220 |
| Card choice | argmax of the hand-masked card logits over the allowed slots | Same `live_decide` | Match | e1_eval.py:355-378 · agent.py:220 |
| Allowed | hand ∧ cost ≤ floor(elixir **1.3 s ahead**) | hand ∧ colour "ready" ∧ **the same card at that position in the previous read** ∧ cost ≤ elixir read now | Stricter live (finding 8) | e1_eval.py:1343-1361 · agent.py:211-219 |
| Cell | argmax over all 2,304 half-tile cells, no zone mask. The engine gets the cell centre. | Same argmax, then snapped to the **tile centre** | Right for 1x1 and 3x3 cards. **Wrong for Tesla** (finding 1). | e1_eval.py:378,1636 · agent.py:223-229 |
| Cell → pixel | (not applicable) | BoardWarp affine from the device yaml. It equals BuildABot's grid within 0.1 px. | Match (code). The yaml itself says it is not checked on our own frames. | control.py:107-120, mi9se_720x1280.yaml |
| Cadence | Every 10 ticks (0.5 s). After a play: the next decision on the first grid tick after landing (about +1.5 s). | Every 0.5 s. After a play: confirm (≤ 1.2 s), +0.5 s, then the hand-stability reset blocks one more read. Median gap after a play 0.89 s, and the next possible play comes about 1.4 s later. | Close | e1_eval.py:1405-1412 · agent.py:386-405 |
| What the model sees vs when the play lands | The **whole** state 26 ticks (1.3 s) ahead: every unit by entity-id velocity, the clock, my elixir, the opponent's estimate plus regen. Play lands at +26. This matches training at shift 0, where the row's state is at the play tick. | Enemy units only, moved by 0.7 s of velocity computed from **timer-second** stamps. Clock, elixir and own units are not advanced. Real latency from frame to tap is about 0.3 to 0.5 s; measured: reads take 105 ms median. | **Mismatch** (finding 2) | e1_eval.py:1185-1236, extrapolate.py docstring · agent.py:45,151-173 |
| past = what counts as done | Every accepted play at its landing tick, at the cell centre | Plays confirmed by a change in the hand read (all 285 were confirmed), at the timer-second tick, at the snapped tile centre | Close | e1_eval.py:1228,1665 · agent.py:390-403 |
| Match start | Tick 0, 6 elixir. Can decide at once. | First read with timer confidence ≥ 0.95 is at about t=4 (2:56). Tracker, done, prev_hand, prev_enemy, opp and spells are all reset. | Match (4 s late start, harmless) | agent.py:370-376 |
| Match end | Engine end | No timer for 8 s | Match | agent.py:359-368 |

## 3. Findings, ranked by expected impact on play quality

**1. Tesla taps land 0.5 tile off in x and in y: tile-centre snapping, but Tesla sits on tile corners.** The data part is VERIFIED; how the game resolves the tap is SUSPECTED.
All 6,429 Tesla plays in two IL_Replay shards have `raw_x % 1000 == 0` and `raw_y % 1000 == 0`, so a 2x2 building
centres on a tile corner. Every other card checked (X-Bow, Knight, Archers, Skeletons, Fireball, Log, Electro Spirit,
Cannon, ...) sits on a tile centre. Under the `floor` grid, a corner label at tile k becomes cell 2k, whose centre is
k + 0.25. The old tap would have been nearest the intended corner. The new snap `(floor(x*18)+0.5)/18`
(agent.py:228-229, commit c4c70ae) moves it to k + 0.5, which is the same distance from all four corners. The game then
chooses one of those corners by its own rule. Tesla is this deck's Hog/Ram answer, and the comment at agent.py:41-44
says it "went down after Hogs / Rams had crossed".
*Fix:* snap per card from the measured lattice. For `tesla` use `round(x*18)/18`, `round(y*32)/32` (the corner). Keep
tile centres for the rest. Better: a `lattice_of[card]` table built from IL_Replay, so a future 2x2 card is covered.
Use the same point for `past`.

**2. The look-ahead does not match the simulator's, and its velocity is computed from a clock in whole seconds.** The bug is VERIFIED; its impact is SUSPECTED.
`lead()` uses `reads.t_sec`. That value comes from the on-screen `m:ss` timer, so it is an integer (perception.py:220-221).
In match 7, 128 of 283 consecutive reads shared a timer second. For those, `0 < t - p[0]` is false, so the unit gets
no velocity. When the timer does step by 1, the real host time since the previous read is a median 0.50 s, but the code
divides by 1.0. Velocity is therefore about half, and the effective lead is about 0.35 s, not 0.7 s. Separately, the
simulator gives the model a consistent state at the landing tick: all units, the clock, my elixir and the opponent's
estimate. Live moves enemy bodies only.
*Fix:* stamp reads with host `time.monotonic()` (offline: the frame file's ms). Compute velocity from those stamps. Set
`lead_s` to the measured frame-to-landing latency: log frame-arrival, decision and tap times, which none of the logs
have yet. Reads alone take about 0.1 s, so the latency is likely 0.3 to 0.5 s, not the 0.5 to 1 s in the comment,
because the 0.5 s loop wait is not latency. Also advance my elixir and the opponent estimate by the same lead, as
`Match.prepare` does (e1_eval.py:1218-1222).

**3. The policy sees about half the enemy bodies that training rows carry.** SUSPECTED: different matches and decks.
Training rows average 2.4 enemy tokens and 2.2 own tokens per row. Live reads average 0.9 to 1.9 enemy and about 1.5 to
2.3 own per read. Enemy HP is always fed as full (1.0 against the training mean of 0.84). The simulator arm runs with
**every** noise source off (`live_cfg` → `parse_noise_off(all)`, e1_view.py:66-73,172-182), so nothing in the pipeline
has measured the policy's behaviour under the live detector's recall.
*Fix (measurement first):* label a few hundred saved frames (`--save-frames`) to get the enemy recall of `units_tiles`.
Then run the sim arm with `recall`/`false_pos` noise **on** at that rate, to see how much the gate and the defence
degrade. If it hurts, a short-memory track (hold an enemy track for ≤ 1 s after it drops out, as
`opp_plays.ScreenOppPlays` already does) is the cheap mitigation.

**4. The uncommitted TowerTracker BIG_DROP rule can freeze a tower that is under steady attack, and then never mark it destroyed.** VERIFIED (scripted).
In `update`, a drop over 1,000 waits until the next reading agrees with the pending one within 3%. Script: a princess
read at 2,900, 4 unread reads, then 1,700, 1,550, 1,400, ... 200, then unread. Each new reading differs from the pending
one by more than 3%, so `cur` stays at 2,900 the whole time (frac 0.95). Because frac never drops below `rubble_frac`,
the rubble rule never fires, and the destroyed tower stays alive at 0.95 for the rest of the match. A gap of a few unread
reads followed by real damage is enough to trigger it.
*Fix:* also accept the pending low when the new reading is at or below it: `v <= pl * (1 + BIG_DROP_AGREE)` means
"agrees, or keeps falling". The 2,726/276 alternation from match 6 is still rejected, because 2,726 > 276 x 1.03. Add
this sequence to `test_live_opp_plays.py` or to a tracker test before committing.

**5. Swarm-card bodies get the wrong token class.** VERIFIED.
Training names a Skeleton Army body `skeleton_army`, a Goblin Gang body `goblin_gang`, a Minion Horde body
`minion_horde`, and Barbarian Barrel / Goblin Barrel / Graveyard bodies their troop class (vocab.py:205-228). Live
always emits `skeletons`, `goblins` / `spear_goblins` and `minions`. So 15 enemy "skeletons" form a board the model never
saw: the Skeletons card has 3 bodies.
*Fix:* re-class enemy bodies by the play group `ScreenOppPlays` already infers ("skeleton: 3 -> Skeletons, many ->
Skeleton Army", opp_plays.py header). Map each track's card to the training class with `vocab.engine_unit_id(card,
max_hp)`.

**6. The clock is quantized to whole seconds, so the play just made is sometimes missing from `past`.** VERIFIED.
`tick = round(t_sec*20)` with integer `t_sec`, and `_past` keeps only plays with `tk < t`. In 35 of 285 plays the next
decision read the same timer second, so it saw `past` without that play. Only 1 of those played again, because the
stability reset also blocked them. The dt values of past plays carry ±1 s of error.
*Fix:* one `MatchClock`: anchor t at each timer transition and interpolate with host monotonic time. Use it for `tick`,
`past`, `own_fix`, `lead` and the opponent-elixir counter.

**7. An unread elixir is fed as 0.5 elixir with the exact flag set.** VERIFIED (37 decisions; agent.py:194).
*Fix:* hold the last elixir read and add regen since then (`opp_elixir_count.regen_between`). Use the same value for
the allowed mask.

**8. The live allowed mask is stricter than the simulator's.** VERIFIED (logs).
`prev_hand = None` after every play (agent.py:404) and the requirement that a card appear at the same position in two
reads blocked 186 decisions (109 right after a play or the first read, 77 unstable reads). 58 of those had p > tau.
The simulator also lets a card through that becomes affordable within the 1.3 s look-ahead.
*Fix:* after a confirmed play, seed `prev_hand` from the confirm loop's last `read_cards` (`h2`), so the next read can
play. Keep the stability rule only for a position whose card changed.

**9. Unit HP is always fed as full.** VERIFIED. Training mean 0.84, with hp > 1 for some evolved/hero bodies. A Hog
at 10% HP looks full. This cannot be fixed cheaply without reading health bars, and the simulator arm does not show this
case either (`unit_hp` noise off keeps the true HP). Low.

**10. Spell tokens.** Training rows never contain one. Live puts the rare `giant_snowball` detection in as `is_spell=1`.
VERIFIED, negligible. For exact fidelity, drop the `spells` from `board()`.

**Checked and found consistent:** board frame and tower lanes; deck, hand, next, past identities and forms; canonical deck
order; `sc` slot columns zeroed; conf, deploying, age, side; token ranking and truncation; elixir start and regen
schedule (6.0 at t=0, so the live t=0 matches engine tick 0 within 1 s); the double and overtime flags; tau 0.35;
anti-stall off; card argmax over allowed; the half-tile `floor` grid and `cell_xy`; board → pixel. The rate of plays per
decision (live 12.5% against about 12% in the simulator) and the plays per minute are comparable.
