# Training and testing review

**Short answer:** no loss bug and no replay leak between splits. There are two separate tower faults, not one.
- **Labels:** the generalist's training replays are worse than the wiki's figure for the fine-tune set.
- **Live checkpoint:** it cannot tell *which* princess tower fell, even where the labels are clean. The bigger 12-epoch generalist can.

No test looks at behaviour, and the simulator's ranking has not predicted live play. "The fine-tune is worse live" is also not statistically settled.

## Findings

**1. The live model (d256x4) does not know which enemy princess tower is down. VERIFIED (offline).**

Pocket labels are 96% on the dead side in the generalist set (22,385 rows) and 99% in the X-Bow set (962), so label noise cannot explain this. On 137 held-out rows where a human played the pocket:

| Model | Top cells in the enemy half | On the standing tower's side (illegal) |
|---|---|---|
| d256x4, 6 epochs (live) | 79 | **25 (32%)** |
| d256x6, 12 epochs | 94 | 2 |
| Fine-tune of d256x6 | 97 | 3 |

- Swapping the L/R tower flags moves the X-Bow cell distribution by 0.037 (total variation) in d256x4 and 0.264 in d256x6.
- Live, judged by the tower state the model was fed: d256x4 put 20 of 75 pocket plays on the standing side (17 of 53 in auto23). The fine-tune did so in 0 of 10. auto23 also had tower-HP misreads, so the live part is INFERRED.
- **Effect:** the wiki's "it learned that the flag means nothing" is only half the cause. A clean-data fine-tune started from d256x4 may not fix it.
- **Where:** towers enter only through the global vector (`model_gen.py:322`), with no token on the board. `tower_refine.py` adds one but is unused in these checkpoints.
- **Fix:** start from `gen_d256x6_e12_s0.pt`, and test adding TowerRefine. Depth and epochs changed together, so I cannot say which one helped.

**2. The generalist's boards are much less faithful than the 27% wrong-crown figure. VERIFIED.**
- I sampled 1,500 of its 35,000 replays: crowns agree in **58%** and the winner in **72%**. Mean tower HP error is 891.
- The replay logs already said so: `crowns_same_rate` 0.57 for the 1115 corpus and 0.54 for the parent corpus. Nothing gates on it (`replay_resim.py:353`).
- X-Bows with one tower down: 37% dead lane (n=351). Mortar: 53% (n=1,006).
- d256x6 reads the flags correctly but still does not leave the dead lane in its own half. Removing a tower moves dead-lane mass only from 0.51 to 0.52. That part is the labels.
- **Fix:** filter the *generalist* data too, not only the fine-tune.

**3. The simulator's ranking has not predicted live results. VERIFIED numbers, INFERRED conclusion.**
- The calibrated-noise panel finished during this review: fine-tune 41.0%, d256x4 29.0%, **+12.0 ±8.7** (n=200 pairs). The earlier "realistic" noise gave 0.0 ±9.1.
- Live went the other way: 1 of 8 against 12 of 25. If the fine-tune were truly 10 points better, 1 win or fewer in 8 has about a 2% chance.
- What the panel measures is beating one frozen d256x4 that plays at tau 0.27 (`search_s0.py:129`). That opponent shares the same blind spots. All cards are level 11 and only our deck has forms.
- Behaviour differs too. The same model at tau 0.65 plays at 6.77 elixir in the clean sim and 5.0–5.5 live (live reads whole elixir, so about 0.5 of the gap is rounding). X-Bows are 5.2 per match against 2.3–3.8.
- The calibrated runs did not use `--record-plays`, so this cannot be checked under noise.
- **Fix:** use the panel only to reject. Require it to reproduce live elixir at play and X-Bow rate first.

**4. "The fine-tune is worse live" is not settled. VERIFIED.**
- Wins, 1/8 against 12/25: Fisher p = 0.11. Against auto24 alone: p = 0.13.
- Crown margin p = 0.034 and tower HP margin p = 0.029. Both were chosen after seeing the result, and the runs were in different sessions.
- Reverting was reasonable. Treating it as proof is not.

**5. No test checks what a trained model does. VERIFIED by searching the test names and files.**
- `test_model_gen.py:149` checks that the mirror function round-trips, not that a trained model mirrors.
- The tower test below takes under two minutes on the Mac and would have flagged finding 1.

**6. Rare decisive rows get no extra weight. VERIFIED.**
- The cell loss is a plain mean over play rows (`train_gen.py:162`).
- Rows with one enemy princess down are 12% of play rows; pocket plays are 1.1%.
- `--row-weights` exists (`train_gen.py:498`) but was not used.
- **Fix:** weight tower-down rows, only *after* filtering. Weighting now would amplify the wrong labels.

**7. The live checkpoint is undertrained, and most data is unused. VERIFIED.**
- d256x4's best epoch was its last (6 of 6). Train and validation are close: tile 0.265 / 0.261, card 0.650 / 0.630.
- d256x6 reached tile 0.275 and card 0.644, with a mild gap (train 0.288 / 0.675).
- Only 35,000 of about 348,000 simulated replays were used, because of dataset-build memory.
- One seed per model.

**8. Selection and validation are weak. VERIFIED.**
- There is no untouched test set.
- In the fine-tune, "v3val" is exactly the validation set (53,126 rows), so it is not a second opinion.
- In all generalist runs v3val was **silently empty**. The flag defaults to the icebow deck (`dataset_gen.py:733`), so X-Bow play was never scored.
- Selection used tile accuracy only. Fine-tune epochs 4–10 differ by 0.003, about one standard error.

**9. The panel lacks a control. VERIFIED.**
- The fine-tune of d256x6 was compared with d256x4, never with plain d256x6. The gain may come from size or epochs.
- The like-for-like fine-tune of d256x4 gained +6.5 ±8.9, which is unresolved.

**10. Placement labels carry avoidable noise. VERIFIED, low priority.**
- Training used `--grid floor`. 30% of half-tile labels land one cell off, 52% after mirroring, which adds about 0.5 nats of irreducible cell loss.
- The tile stays correct, and choosing the best tile instead of the best cell gave no significant gain (z = 1.5 and 0.2).
- **Fix:** use `--grid lattice` at the next full retrain. There is no label smoothing; a small spatial one is worth a trial.

## Behaviour tests on d256x4 (held-out rows)

| Test | Result | Verdict |
|---|---|---|
| Mirror the board | Gate flips 1.4%, card changes 3.0% (n=5,000); lane flips 2.8% on clear-lane plays (n=2,164), X-Bow 6.5% (n=384) | Pass |
| Swap L/R tower flags | X-Bow distribution moves 0.037 (n=133) | **Fail** |
| Pocket on the correct side | 32% illegal (25 of 79) | **Fail** |
| Remove one enemy tower | Pocket mass splits equally between sides (0.011 / 0.011) | **Fail** |
| Legal placement, both towers up | 0 illegal top cells (n=1,631) | Pass |
| Elixir sweep 0–10 | Mean gate rises 0.07 to 0.85; 4.1% of rows drop by more than 0.05 (n=1,500) | Pass |
| Gate calibration | Error 0.023 on the training mix | Pass |
| Unit HP forced to 1.0, as live | 7.5% of gate decisions flip | **Weak** |
| One random enemy missed | Gate flips 9.7%, top card changes 20% (n=1,229) | **Weak** |
| Against humans, my princess down | X-Bow chosen 32% vs 21% (n=72 plays); fine-tune 21% | **Weak** |
| Against humans, enemy princess down | X-Bow chosen 22% vs 14% (n=117 plays) | **Weak** |

The gate's probability refers to the sampled rows (41% plays), not to a live decision (about 11% plays). Re-tune tau whenever the row sampling changes.

## Live matches needed

- **By win rate, per version (80% power):** 50 vs 60% needs 385, 50 vs 65% needs 167, 50 vs 70% needs 90. Matches ran about 5 minutes apart, so 385 is roughly 31 hours per version.
- **Crown or HP margin does not help:** in the sim it was no more sensitive than wins.
- **Elixir at play is sensitive but does not track winning.** About 17 matches per version detect a 0.5 change, but its correlation with winning in the sim is −0.10 to +0.19. Use it as an alarm, not a score.
- **Best per match:** run both versions on the *same logged frames*, about 350 paired decisions per match, and count known faults. Then alternate versions match by match in one session.

## Retraining protocol

1. **Freeze the tests.** Set aside a test split by replay tag that is never used for selection. Fix v3val with `--ref-deck xbow30`. Turn the table above into a script.
2. **Clean the data.** Keep replays whose crowns agree, and drop rows with impossible tower states. Agreement alone is not enough: the wiki found 48% dead lane at 120–180 s even in agreeing replays. Gate: X-Bow dead-lane share near the trusted rows (9–12%). *Logged: 35k build 2 min 12 s; fine-tune build 3 min 17 s. No filtered build is logged.*
3. **Quick check.** Run the behaviour tests and a sim panel on the existing d256x6 generalist. It has never been played in either. *Logged: 8–10 min per 200-seed panel.*
4. **Train the generalist on clean data:** d256x6, 12 epochs, lattice grid, with and without TowerRefine. *Logged: 8 h 3 min for d256x6 on 4.35M rows; 2 h 10 min for d256x4 at 6 epochs. None for TowerRefine or larger data.*
5. **Fine-tune on clean X-Bow rows,** with tower-down rows weighted and `--select cell_gate`. *Logged: 29 min.*
6. **Gates before live play:**
   - illegal pocket side at most 3%
   - with a tower removed, X-Bow mass moves clearly to the live lane
   - mirror and legality no worse than today
   - no situation row worse than the parent
   - calibrated panel not worse than the parent, with plays recorded
7. **Live:** alternate with the current model. Stop the new one at 1 win or fewer in 8 (3.5% chance if it is truly 50%). Otherwise call it "not worse", not "better".

## What is sound

- **Splits:** 743 replays are shared by the two sets with 0 split mismatches, so none crosses between training and validation. No duplicate matches turned up in the fine-tune set (first 12 plays compared).
- **Loss code:** masking, mirroring and the gate loss are correct.
- **Comparison method:** the paired-seed panel and its stated error bars are right.

## Not checked

- Player overlap between splits: the data is anonymised, so it cannot be checked.
- Whether tower-down behaviour costs wins.
- Whether the panel's decks match opponents at 4,600 trophies.
- Seed-to-seed variation.
- The elixir sweep and calibration on the fine-tune: I stopped that run because it was too slow.

My scripts are in `scripts/method`; `t3.py` and `t3b.py` are the tower tests. I changed nothing in the project, the wiki or the box. Some of my Mac runs took longer than the one-minute guideline.
