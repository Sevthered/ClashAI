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

# Lead 2 tested offline: a simulator check on the defence (2026-12-24, 23:50)

`defence_check.py` (candidates, simulate), `defence_report.py`. The 77 lone bridge attacks; a choice = one of the model's 4 best affordable cards on one of that card's 4 best cells. The
chooser sees what the reader saw; the judge varies what it could not know (enemy tile +-1, landing +-0.3 s, enemy level +-1).

| mean tower damage where the model plays in the first reads | nothing | model | random candidate | same card, best tile | card and tile | only if > 300 better |
|---|---|---|---|---|---|---|
| d256x4 (live), 50 attacks | 1875 | 637 | 1043 | 544 | 296 | **282** (19 overruled: 19 better, 0 worse) |
| d256x6 at epoch 5, 52 attacks | 1867 | 764 | 1061 | 596 | 256 | **275** (24 overruled: 24 better, 0 worse) |

- d256x4: -355 [-503, -214] a lone attack. Mostly the CARD, not the tile (Archers, X-Bow and Tesla instead of Knight and Skeletons); 3.9 elixir against 3.0 without the overrule rule.
- Real-game evidence: 37 clean live attacks grouped by what the sim says of our real replies: fine (<= 150) 173 live damage (n 11), between 395 (12), bad (> 500) 782 (14);
  fine v bad permutation p 0.0002. The 1.8 s delay was fitted on these same attacks.
- Limits: judge and chooser are the same simulator; only one of our cards is simulated; lone attackers only; elixir after the defence and the counter-attack are not valued.
- Cost live: ~16 candidates x 3 timings = 48 runs, about 0.1 s with 4 workers on the Mac.

# Why training slowed by a quarter (2026-12-24)

Not the clocks (1950 MHz, 72 C, no thermal limit; Afterburner +165 core, +200 memory, 100% power) and nothing else on the GPU. The card was full: each end-of-epoch evaluation left cached
memory reserved, so Windows kept 1.27 GB of the trainer in system memory ("Shared Usage" of vmwp). 2,480 -> 1,910 rows/s from the first evaluation on; the same step in the 12-23 run.
Fixed: `torch.cuda.empty_cache()` after each evaluation (`b9325dc`); restarted from the state saved 3 s earlier at 23:45: 2,439 rows/s.

# The defence check, built (2026-12-25, `pipeline/live/defence.py`, `defence_sim.py`; `--defence-check off|shadow|on|alternate`, default off)

Before the model's FIRST answer to a LONE attack is tapped, the simulator plays the model's own 4 best cards on their 4 best places (as `LivePolicy.options` ranks them) and swaps the play
only when that saves > 300 tower damage, plus 100 for each extra elixir; losing a princess counts 1,500 beyond her HP. 25 ms typical, 73 ms worst of 124; the model never waits more than 0.45 s.

- **Which attackers.** `sim_v_live.py`, 145 clean lone attacks, 12 s window. Hog Rider / Princess / Battle Ram / Royal Hogs (delay fitted on them): sim 381, live 482, rank correlation 0.59.
  Every other attacker (n 106, never used for fitting): 165 against 146, so right on average, but rank correlation 0.22. So it acts on the four and only logs the rest.
- **On 88 logged matches through the real code** (`defence_replay.py`; judged in worlds it did not see): the four, 25 answers: d256x4 751 -> 346, 12 swaps, 11 better, 0 worse; d256x6 epoch 6
  575 -> 302, 12 swaps, 11 better, 0 worse. Logged only: 408 -> 163 and 440 -> 228.
- **It acts rarely: 12 swaps in 88 matches.** ~115 HP saved a match of ~4,500 lost (2-3%); with every attacker enabled ~5%. A win-rate effect cannot be seen in tens of matches. The way to a large
  effect is attacks that are not alone, which needs a board with several enemies, their HP, and a new comparison with live damage.
- Judge and chooser share a simulator: the live gain is probably smaller.
- Fresh-context review (8 findings): fixed a freeze when the simulator hangs, company lost for one read, the worth of a falling tower, pocket plays, and shadow mode now taps first.
  Not a fault: Fireball level 10 is right for the validation matches (12 only since 2026-12-24 21:34 local).
- Video test: `defence_video.py` runs run_live on saved frames.
