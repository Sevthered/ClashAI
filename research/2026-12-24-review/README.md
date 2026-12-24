# Code review of the 16 unpushed commits, and what to try next (2026-12-24, night)

## Review (fresh-context, `fork/live-bridge-capture-control...cc3a5d5`): 10 findings, all confirmed in the code

| Where | Fault | Now |
|---|---|---|
| `live/agent.py` loop | one misread timer (2:40 as 0:40) made the next good reads look like a new match; `--matches 1` stopped mid-battle | compares with the confirmed clock, not in a match's first 30 s |
| `live/agent.py` TowerTracker | a King that fell far while unread (2100 -> 950) stayed at 2100 to the end | after 5 s unread a lower value is taken |
| `live/agent.py` loop | a play cut off by a lost link was forgotten: no log, a guard could answer twice | settled on the first read after the reopen |
| `live/agent.py` | after an unconfirmed play the guessed next card was one off | the cycle count starts again |
| `live/guards.py` | the Hog Rider tile was also used for Mother Witch's hogs (added the same evening) | Hog Rider only |
| `replay_resim.py` | one side's ability button that is not ready held up the other side's by up to 1 s | one queue a side. **The running retrain's data was built with the fault** |
| `rl_royale.py`, `train_gen.py` | RL from a `--body-names` checkpoint would train on the old unit names | the flag travels with the checkpoint (not run: no RL job uses it yet) |
| `dataset_gen.py` | `--late-extra` without `--sample` did nothing | refused |
| `live/duel.py` (2) | wrong damage for a fallen tower; default deck refused | script removed (idea dropped by the owner) |

New tests fail on the old code and pass now (4 live, 1 re-simulation). 15 older tests fail on this Mac before and after alike (files that exist only on the box or are gone).
None of the live faults shows in the auto28-30 logs (no lost link, no unconfirmed play in auto30): they do not explain the losses.

## Why the win rate fell: mostly the opponents

- 25-21 while climbing from 4,300 to 4,600 trophies (12-21), 15-29 since at the 4,600 floor. The fall starts on 12-22 (7-9), BEFORE the 12-23 fixes.
- `run_stats.py`, towers per match before (n 53) / after (n 28) the fixes: taken 1.34 +-0.13 / 1.43 +-0.19, given 1.38 +-0.14 / 1.27 +-0.21: no clear change.
  Clear change: elixir at play 5.40 +-0.14 -> 5.99 +-0.20 (the model waits longer). Compare versions by damage per match, and only at the same trophies.

## What takes our towers (`loss_causes.py`, 28 matches since 12-23)

- Hog Rider near the tower for 17.6% of the damage (9.1% before), then Witch 6.6%, skeletons 6.4%, goblins 6.1%.
- 56% of the damage comes when we had under 5 elixir 4-8 s earlier; 44% of all reads are under 5.
- 23% with no enemy body read near the tower: spells, or units the reader misses. Not split yet.

## Leads

1. **Self-play after imitation.** RoyaleFish (Apache-2.0 code; its README forbids use in the real game, so ideas only) reports, against its own frozen generalist, 400 games: a specialist deck 26% ->
   56% after imitation -> 68% after self-play. Its 68% fell to 36% with a real 1.5 s command delay it had failed to train with (PR 11, 12). Our rows, panel and live agent do model the delay.
   The repo has the self-play code (`rl_royale.py`). Largest reported gain, largest cost.
2. **A simulator check on the model's defence.** At a decision with an attack on our side, simulate the model's own top choices from the read board and take the best. Test-time search on top of a
   learned policy is established (Stratego, Nature 2026, arXiv 2511.07312; look-ahead on policy nets, IJCAI 2024, arXiv 2312.15220), but there on self-play policies and exact game rules. Ours: ~230 simulations a second per core, sim v live rank
   correlation 0.57. Offline first: would it have chosen better in the 77 logged attacks?
3. **Card levels.** `levels.py`, 18 common attacks, best tile: everything at 11 cuts the damage by ~16% (sum over our cards); Tesla (10) 483 -> 276, Skeletons (9) 1413 -> 1114. Our princess
   towers are level 9 against 11. Upgrading the tower, Tesla and Skeletons is the cheapest gain and needs no code.
4. **tau.** Since the fixes the model holds its elixir longer; re-tune on the new checkpoint, by damage per match.
5. Split the 23% unseen damage (frames are saved) before any reader work.
'''
