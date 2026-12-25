# Attacks with several enemies: can the simulator judge a full board? (2026-12-25, night)

Yes, well enough to help, with a discount of about two thirds. 88 logged matches (auto23-30), RoyaleSim 0.1.73, nothing changed in the live agent.

## Why it matters (`share.py`)
4,361 tower HP lost a match. With two or more DIFFERENT enemy cards on our side in the 3 s before: **81%**; one card 17%; none seen 1%. The lone-attack check of 2026-12-24 can touch 2-3%.

## Can it predict a real board? (`board_v_live.py`)
Every enemy body the reader sees is put down (1,100 windows of 6 s, 663 of 9 s, no new enemy card in the window), with our bodies, real tower HP and our real plays.
- Two or more enemy cards, 6 s: rank correlation with the live damage 0.36 (0.47 when nobody new shows up), mean error 203 against 262 for "always the mean". Counting bodies: -0.10.
- Unit HP is not read; full HP, 75%, 50% and 35% for everybody give nearly the same ranking. The simulator overstates the damage about threefold (weight of the threat 0.34 [0.22, 0.47] at 9 s).
- 6 s is too short to see our own reply (effect 0.25 [0.05, 0.45], 0.07 with nobody new). At 9 s it is as real as the threat: 0.32 [0.15, 0.51].

## Is it right about WHICH card? (`board_check.py`, `regret_v_live.py`)
Regret = simulated loss of the play we really made - simulated loss of the model's best other choice. 1,484 real plays, damage read live over the next 10 s, intervals over whole matches:

| | n | live HP lost per HP of regret | with the size of the threat held fixed too |
|---|---|---|---|
| all | 1484 | 0.41 [0.26, 0.59] | 0.27 [0.10, 0.49] |
| two or more enemy cards | 865 | 0.45 [0.28, 0.69] | **0.33 [0.13, 0.57]** |
| ... and no new enemy card | 339 | 0.64 [0.33, 1.01] | 0.50 [0.15, 0.90] |

Same threat, poor v good choice, two or more cards: undefended 300-900: 573 v 311; 900-1600: 521 v 571 (no difference); 1600+: 1002 v 626. Halves: auto23-26 0.18 [0.00, 0.39], auto27-30
0.35 [0.08, 0.72]. Observational: the model's own judgement and ours are not randomised.

## What a full-board check would do (`board_check.py report`, d256x4)
20.5 plays a match with an enemy on our side, 11.9 of them against two or more cards. Overruling only above 300 HP (+100 an extra elixir, half the worth of the damage we deal counted against it):

| | swaps a match | saves each, simulated | better / worse in unseen worlds | a match after a 0.32 discount |
|---|---|---|---|---|
| one enemy card | 1.0 | 420 | 69 / 1 | 137 |
| two or more | 2.3 | 412 | 165 / 6 | 301 |

Together ~440 HP a match = ~10% of our tower damage (3-17% over the discount's interval). Most swaps keep the card and move the tile (Archers, Tesla, Knight). Elixir 2.4 -> 3.3.
- It does not trade attack for defence: in the 10 s after the play we deal 354 HP with the swap, 265 without (n 291).
- Seeing 10% live needs ~140 matches a side (SD of the damage a match ~1,200 HP). The regret test above, on live swaps, needs far fewer.

## What limits it
1. Unit HP (40% of units are damaged; HP bars are on screen). 2. What the reader misses or misnames. 3. The enemy's next card. 4. Champions have no level 10: left out (few).
Cost: ~270 board fights a second per worker, so 17 choices x 3 timings = ~50 ms with 4 workers.
'''

# Built (2026-12-25, `--defence-check off|shadow|on|alternate|coin`, `--defence-scope board|lone`, default off)

Every play of the model while an enemy is on our side is compared with its own other choices on the board as read, 10 s, enemies at 70% HP, ones lost for a read included. Swapped when that saves
more than 300 simulated HP, 300 more an extra elixir; half of the damage we deal counts; an X-Bow of the model is never overruled; an enemy without a simulator body = only logged.

- Fresh-context review: 8 findings, all fixed. The two that mattered: a fight stopped at the first fallen tower or the last dead enemy, so choices were judged over different times.
- **Re-validated after that fix** (`regret_v_live.py held 10`): two or more enemy cards 0.25 live HP per HP of regret [0.08, 0.45] at the same threat (n 964); poor v good choice: 382 v 212, 488 v 387,
  769 v 639 for undefended 300-900 / 900-1600 / 1600+. auto23-26 alone 0.12 [-0.04, 0.29], auto27-30 0.33 [0.11, 0.62]. This replaces the 0.33 above.
- Whole code path on 88 matches (`board_replay.py`): d256x4 3.8 swaps a match, 60% the same card moved, 250 better / 14 worse in unseen worlds, elixir 2.5 -> 2.9, ~380 live HP a match (~9%, 3-16%);
  d256x6 epoch 7: 3.4, 234 / 8, ~390. 18-22 ms typical, 131 ms worst.
- `coin` plays each swap on the toss of a coin and logs both: the cleanest live test. ~600 HP SD of the damage in 10 s, ~100 HP expected a swap: about 560 swaps a side, ~300 matches. A check of
  "does no harm" needs far fewer.
