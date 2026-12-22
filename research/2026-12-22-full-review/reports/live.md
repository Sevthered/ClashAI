I reviewed all of `pipeline/live/*.py`, the live tests and tonight's diff. I mined auto24-27: 34 `match_start` blocks, 32 of them full matches. I also drove the real `run_live` on recorded frames with a fake phone and fake clock. The existing live tests pass. Nothing in the repo or wiki was changed.

## Findings, most important first

**1. Barrel answers go to princess towers that are already down.** VERIFIED
- **Claim:** `BarrelWatch` picks the target only from the screen side (`MY_TOWERS`). `barrel_threat` never receives `alive`. Once a princess is down, a barrel on that side is really aimed at my King.
- **Case:** auto27 match 1, t 135.5 (jsonl line 249), left tower dead.
  - In frames a27/f_000027951807 to f_000027954133 a real Goblin Barrel flies to my King, and the Electro Spirit is cast at the dead left tower.
  - King HP then goes 1356 → 356 between t 138 and 142, and the match was lost 1-3.
- **How often:** 10 of the 25 live barrel casts, in 5 matches (auto24 m4, m5, m7; auto25 m8; auto27 m1), went to a lane already at 0. The two others I checked by eye (auto24 m4 t146, auto25 m8 t118) showed no barrel. The launch rule changes which sightings confirm, not the target; a synthetic dead-lane barrel still returns "L".
- **Where:** `barrel.py:23,103-121,142-143`; `agent.py:623-632`.
- **Fix:** pass `alive` in. If the lane is dead, target the King with a spot that fits (the code comment says a Log behind the King does not), or skip the answer.
- **Tests:** none cover it. The "15 of 15 real" score counts confirmations, not where the answer landed.

**2. Dropped digits still collapse tower HP.** VERIFIED; the 2026-12-21 fix is only partial.
- **Claim:** `dropped_digit` catches a lost digit only when the rest matches the previous value exactly. If damage lands at the same time, the misread is accepted. Doubled digits seem especially prone (1511 → 151, 1110 → 110, 1111 → 111), which fits the greedy CTC decode merging repeats (that cause is INFERRED).
- **Evidence:**

| Match | On screen | Read as | Held for |
|---|---|---|---|
| auto26 m8, t 145-164 (f_000026934074) | 1511 | 151, so 53% → 5% | 18.9 s |
| auto24 m9, t 70-130 (f_000008557069) | 1110 | 110 | 60 s |
| auto26 m5, t 246 (f_000026154761) | 2681 | 681 | 4.9 s |

- **How often:** replaying the logged reads through the current tracker gives 16 false-low episodes in 13 matches, about 111 s in total. One of them (auto26 m6) is a covered tower called rubble, not a digit error.
- **Where:** `agent.py:157-194`; `perception.py:118-135`.
- **Fix:** when a read has fewer digits than the current value, test whether inserting one digit gives a smaller plausible drop. If so, hold it as refused. Also fix the repeat merge in the decoder.
- **Tests:** they cover only exact drops.

**3. Any button of the right colour in the right place gets tapped, on any screen.** Logic VERIFIED; whether such popups exist is INFERRED.
- **Claim:** the `menus.py` docstring says other popups get no tap. In fact `gift_add`, `gift_close`, `result` and `menu` are each one colour patch, with no check that a match just ended or that the gift panel was opened, and no cap.
- **Reproduced on synthetic screens over 20 s:**
  - gold button at the Close spot: 14 taps
  - blue button at the Close spot: 14 taps
  - yellow button at the Battle spot: a tap every 6 s
  - low blue button: a gift-box tap, then OK taps
- **Risk:** an offer, claim or upgrade popup with a button there would be pressed, possibly spending gold or gems. A Google Play sheet should be stopped by the foreground check, after up to about 2 s.
- **How often:** 0 in the recordings. The menu does show "Special Offer Available" (a26/f_000024699808).
- **Where:** `menus.py:112-131`; `agent.py:766-794`.
- **Fix:** allow gift screens only after our own gift tap, and `result` only after a match. Require a second landmark for each screen, cap every action, and stop and save a frame when a cap is hit.

**4. Eight seconds without a timer in mid-match ends the match for the agent.** VERIFIED in simulation; 0 cases recorded.
- **Case:** I hid the timer for 9.5 s in auto27 m7.
  - The log shows `match_end`, then `match_start`.
  - Hand, opponent, play and guard memory are lost.
  - The already destroyed enemy left tower is then fed as full and standing, because "never read" means 1.0.
  - With the match cap reached (`--matches 1`), the agent exits mid-match with code 0.
- **Likely triggers:** a reconnect or a notification over the clock. Starting the agent mid-match hits the same tower problem.
- **Where:** `agent.py:797-812,821-838,381`.
- **Fix:** end the match only on a result or menu screen, or when the new timer is near 3:00. Otherwise resume with the old state. Treat a princess unread for 15 s from the start as unknown, not full.

**5. No protection against a frozen or broken video stream.** VERIFIED in simulation; 0 cases recorded.
- **Frozen on a frame where it wants to play:** 64 taps in the next 60 s on the stale picture, and no warning ever, because `idle_since` keeps being refreshed.
- **Socket error:** `RuntimeError: scrcpy frame reader failed` kills the agent mid-match. There is no reconnect. From reading the code, a send error or a full disk does the same.
- **Where:** `agent.py:760-763,817`; `capture.py` `_check`.
- **Fix:** no taps if the frame is older than about 2 s while in battle. Reopen the link on error and keep the match state.

**6. While a confirmed barrel waits for its Log time, the model can spend that Log.** VERIFIED by a reproduced call; live frequency unknown.
- **Case:** `barrel_slot` is None until `cast_at`, so the normal policy runs. On the frame of auto27 line 278 (4 elixir, Log in hand, Log due in 0.5 s) it plays Fireball and leaves 0.
- **How often:** across all reads with the Log affordable, the model spends the Log or its elixir on 6.1% (292 of 4,784). That is roughly the risk per waiting read.
- **Where:** `agent.py:451-457,479-487`.
- **Fix:** while a barrel is pending, block the Log and any play that leaves less than 2 elixir.

**7. After an overtime ending the agent keeps "playing" for 2-5 s.** VERIFIED
- **Claim:** the timer stays lit after the match ends, the hand bar is gone, and an unread elixir falls back to `last_elixir`.
- **How often:** 10 of 10 overtime matches had these reads. In 6 of them phantom cards were tapped, and 3 of those were logged as accepted (auto24 lines 2047, 2871, 2875).
- **Risk:** hand slot 1 is at pixel (230, 1146), inside the "Play Again" button. Auto24 m8 tapped it 6 s before the result screen. A hit would start a match outside the cap.
- **`frozen_result` works:** replaying the end of auto27 m4 with the current code reaches OK instead of looping. It acts only once OK is visible, so this gap remains.
- **Where:** `agent.py:436,764`.
- **Fix:** never play when elixir is unread. After 2 such reads with 2 or more blank slots, treat the match as over.

**8. Long waits at full elixir appeared in auto27.** VERIFIED as a fact; the cause is unknown.

| Run | Time at 10 elixir |
|---|---|
| auto24 | 1.8 s |
| auto25 | 0 s |
| auto26 | 3.8 s |
| auto27 | 54.4 s |

- **Example:** auto27 m2, t 92-107 (from line 456): empty board, all four cards ready, right tower already lost, gate 0.39-0.54 against tau 0.65.
- **Context:** auto27 is the `--name-fix` run, but on an empty board the names cannot be the direct cause. Anti-stall is off in the simulator too, by owner decision. The older note "the bot never stalls" no longer holds.
- **Suggestion:** replay these stretches with and without the namer before turning it on by default.

**9. Plays aimed at ground I cannot use are moved by the game, and the log keeps the intended spot.** VERIFIED, low
- **Case:** auto27 line 913, Tesla aimed at tile (9, 6) landed about 4 tiles lower. Auto24 lines 950 and 952 landed at the bridge.
- **How often:** 3 of 1,290 plays with elixir read. `done`, `past` and `own_fix` then use a wrong position.
- **Fix:** mask cells by the current deploy zone.

**10. The main loop has no test.** VERIFIED
- No test calls `run_live` or `run_offline`. Findings 3, 4, 5 and 7 all live there.
- My harness, `sim.py`, runs the real loop on saved frames in seconds and could become a test: `scripts/live/sim.py`

**Earlier fixes:** clock jumps, frame gaps and siege or win-condition answers looked healthy.
- No timer jumps, and no gaps over 3 s except in the auto27 m4 loop.
- The siege rule fired only against a real X-Bow deck.
- One win-condition answer named a card the opponent did not have (auto25 m5 t65, "hog"; that deck has Hog Rider and Royal Hogs).

## Life-cycle table

"Code" means I read the path but have no recording of it.

| Situation | Now | Basis |
|---|---|---|
| Normal end, last-second end, 3-crown, King falls | Handled | recordings |
| Draw (auto24 m9, 3-3) | Handled | recording |
| Overtime end | Phantom taps, risky (7) | recordings |
| Overtime running to 0:00 (auto26 m5) | Handled, no plays | recording |
| OK / Play Again, gift pick, Close, Add to tree | Handled | recordings |
| Clock lit behind the result screen | Handled by the new code | replay |
| Two- to four-star reward chests | Recognised on frames, never opened live | recordings |
| Other chest layouts, or a choice of cards | No tap, stalls; harmless | code |
| Level-up, new arena, trophy-road reward, season or event popup | No tap unless a button matches; **risky** (3) | code |
| Shop offer | Same; **risky**, could spend currency | code |
| Another mode selected | Battle starts whatever is selected; operator's choice | code |
| Reconnect or connection-lost panel | Under 8 s fine; longer **risky** (4) | simulation |
| Notification over the clock | No decisions while hidden; over 8 s as above | code |
| Phone lock | Foreground check should block taps; stalls, no alert | code |
| Battery dead or USB lost | Agent exits with an error | simulation |
| Frozen video | **Risky**, blind taps (5) | simulation |
| Both my princess towers down | Plays on; barrel target wrong (1) | recordings |
| Emotes | No effect seen | a few frames |
| Hero or evolution ability buttons, champions | Never pressed; ability unused, harmless | code |
| Mirror, clone, unusual tower troops | No special handling; names or counts may be wrong | code |

## Not checked

- What real level-up, arena, offer, reconnect or lock screens look like: none are in the recordings.
- Whether notifications really cover the timer on this phone.
- How many of the 10 dead-lane casts the new launch rule would still make.
- Whether finding 2 changed any specific play.
- Long-run memory was only read, not measured. Match state resets each match. Frames take about 200 MB a match with 39 GB free.
