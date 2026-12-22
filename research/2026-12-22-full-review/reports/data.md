**Answer: no, much of the training data is not true, and the fault is as large in the generalist set.** I could not refute the claim. In the 35k set, at least 29% of play rows and 21% of wait rows show a tower state the real match rules out. From 2:00 on it is 42–45% of play rows and 41–43% of wait rows.

The largest cause I found is fixable: ability presses are never replayed. Fix the replay first and filter second.

## Trust by match time (35,000 replays; 1,990,081 play and 2,848,793 wait rows)

"Provably false" means the row, or an earlier row of that replay, contradicts the real final crowns, overtime rules, final tower HP or a pocket deploy. It is a lower bound.

| Share of rows | 0–60 s | 60–120 | 120–180 | 180–240 | 240+ |
|---|---|---|---|---|---|
| Play, provably false | 1.7% | 18% | 45% | 43% | 42% |
| Wait, provably false | 1.5% | 19% | 43% | 42% | 41% |
| Play, no contradiction and no missed ability yet | 86% | 45% | 19% | 13% | 10% |
| Wait, same | 88% | 44% | 20% | 13% | 10% |
| Real plays that made it into rows | 100% | 99% | 97% | 57% | 40% |

## Findings

**1. False tower deaths are in the generalist set. VERIFIED.**
- Of 250,494 play rows with an enemy princess down, 33% are impossible. For my own towers it is 36%. 27% of replays contain such a row.
- The simulator errs in one direction. At 2:59.5 in 22,419 real overtime matches, where the true count is known, it had too many towers down on 7,622 sides and too few on 1,021. Both sides were right in 65% of matches.
- Bridge cards (hog, ram, bandit) with one enemy tower down went to the dead lane 40% of the time (n 12,344). It was 58% on impossible rows and 18% on exact overtime rows.
- INFERRED from that mix: about half of all "enemy tower down" rows are false.
- Effect: the tower flag teaches almost nothing. For the X-Bow, the generalist had only 351 such rows, so that it caused the live X-Bow error is INFERRED.
- Where: `pipeline/replay_resim.py:181-248`, `pipeline/dataset.py:180`. Fix: findings 2 and 3, then the recipe.

**2. Missing ability presses are a main cause. VERIFIED.**
- 89% of matches have presses, 3.06 per match. `match_plan` keeps only `play_card` events.
- Crown agreement falls from 75% with no presses to 46% with six or more.
- I re-simulated 919 matches with presses added (2,301 accepted, 95 found no ready button):

| | As built | With abilities |
|---|---|---|
| Crowns right | 58.4% | 67.4% (gain 8.9 ± 3.2 points) |
| Winner right | 71.2% | 76.8% |
| Tower HP error | 915 | 673 |
| Exact towers at 2:59.5 (n 590) | 64% | 80% |
| Plays kept | 82% | 88% |

- Shifting plays and presses by +10 ticks on top of this added nothing.
- Fix: press the button at the recorded tick in `resim`. The source card is not recorded; I pressed the first ready button, which is a guess when a deck has two.

**3. "Crowns agree" is not a sufficient filter. VERIFIED.**
- Keeping only replays with the right crowns leaves 546,757 provably false rows out of 2,818,150. Adding tower HP error ≤ 600 still leaves 304,533 of 1,740,846.
- Effect: the obvious "clean data" fine-tune would keep the fault.
- Fix: filter by row, not by replay. `replay_resim.py:257` (`agreement`).

**4. Late game is missing, and what remains is selected. VERIFIED.**
- 47% of replays end before all plays are used: 420,162 of 2,410,243 plays are lost, mostly in overtime.
- Overtime rows exist only where the simulator was also level at 3:00.
- Real overtime plays with a tower down on each side: 75,173. In rows: 26,067.
- Where: `replay_resim.py:233-235`. Fix: finding 2 recovers part; upweight the rest.

**5. The parent corpus loses its real tower HP to a field-name mismatch. VERIFIED.**
- `replay_resim.py:114` reads `source_final_tower_hp`. The parent data calls it `final_tower_hitpoints`, with `princess_left` and `princess_right`.
- Tower HP was empty in 300 of 300 sampled records, so no HP check can run on about 216,750 replays.
- Fix: read both names. The real values are in the parquet files.

**6. Final tower HP can be tied to a lane, and nobody uses it. VERIFIED.**
- With `data_i` = 0, princess0 is the left tower in engine coordinates; with 1 it is the right. Exact HP matches were 8% one way and 0% the other (n 16,008 sides).
- This works only when both princesses survive. When one falls, princess0 is always the survivor, so the fallen lane is unknown.

**7. My elixir is too high after unreplayed presses. VERIFIED.**
- At my own plays from 120 s on, it is over by 0.5 or more in 18–20% of cases and by 1.5 or more in 9–11%.
- With three or more own presses, simulated leaked elixir was 9.2 against a real 4.1 (n 575 sides).
- Effect: the gate learns to wait at elixir the human did not have. Opponent elixir has the same fault. Fix: finding 2.

**8. The opening hand is invented, and always the same way. VERIFIED.**
- `deal_order` returns the first deal that fits, and evolution and hero cards come first in the deck list. In all 35,000 replays every such card is in the guessed opening hand.
- At my first play the row shows 2.78 of them. A random deal would give about half of the deck's.
- The hand is exact after four own plays. Affected: 14% of play rows and 22% of wait rows, 64–66% of the first minute.
- Fix: sample a random valid deal, or drop the card loss on those rows. The `card_ok` column in `train_gen.py:38` looks meant for this.

**9. Gate labels have their own faults. VERIFIED, effect INFERRED.**
- Each play is one row, but each wait row stands for 4 s (`wait_stride` 80). At the live 0.5 s loop, tau 0.65 therefore means roughly a 19% chance of a play in that half second. Changing the stride changes what tau means.
- States 0–1 s before a play are never labelled.
- Wait rows stop after my last play, 3.2% of match time, because the hand is called unknown (`dataset.py:269`). After four plays it is known.
- Fix: correct the gate by log(stride ÷ loop time), and keep the final waits.

**10. Validation has the same fault. VERIFIED by construction.** The split is by replay tag only, so held-out scores reward copying false boards. Score on trusted rows only.

## Recipe

1. Rebuild the corpus with ability presses, both HP field names and random valid deals. The last full build took about 30 minutes on 8 workers.
2. Cut each replay at its first contradiction:
   - more towers down than possible (in real overtime, the smaller final crown count)
   - fewer down than that in overtime
   - tower HP more than 150 below its real final value, by lane where known
   - a troop deployed in the pocket of a standing tower
3. Keep a tower-down row only if one of these holds: crowns are right and HP error ≤ 600, the overtime count is exact, or an earlier pocket deploy proves it.
4. Mask the card loss before four own plays.
5. Upweight late and tower-down rows.

Rows surviving steps 2 and 3 on **today's** data, without the rebuild:

| | As trained | Kept |
|---|---|---|
| All rows | 4,838,874 | 3,479,888 |
| Play / wait | 1,990,081 / 2,848,793 | 1,341,352 / 2,138,536 |
| Play, from 120 s | 1,130,354 | 590,835 |
| Play, from 180 s | 383,853 | 220,363 |
| Play, any tower down | 384,760 | 64,289 |
| Play, enemy tower down | 250,494 | 45,716 |
| X-Bow, one enemy tower down | 351 | 104 |

After filtering, bridge cards go to the dead lane 21% of the time, close to the 18% on exact rows. Also dropping everything after the first missed ability leaves 734,567 play rows but only 45,488 from 180 s, so rebuilding is better than filtering alone.

**What it biases:**
- Towards early game: enemy-down plays fall from 12.6% to 3.4% of play rows.
- Towards simple decks: before the lane test, 79% of X-Bow plays survive but 56% of Elixir Golem plays.
- The win/loss balance is unchanged.
- 104 X-Bow rows are too few to teach the lane rule alone. The parent corpus is needed.

## Cheap test that would have caught it

Compare each row's towers with the real final result, and with the known count at 3:00 in overtime matches. It ran in 13 s on all 4.8M rows. Fail the build if more than about 2% of rows are impossible, or if too-many and too-few errors are lopsided. A second check: evolution cards should be in the opening hand about half the time, not 100%.

## Checked and sound

- Tower max HP at level 16 matches the real game exactly (7,728 and 4,858).
- Card costs look right: only 651 accepted plays were delayed for elixir.
- Real crowns always equal towers at 0 HP.
- No form fell back to its base card.
- The seed does not matter (54 matches), and there is no left/right mirror fault between `data_i` classes.

## Could not check

- Whether units and unit HP are right: the dataset has no real board states.
- Card balance beyond tower HP and costs.
- What drives the remaining drift: 25% of matches with no abilities still end with the wrong crowns.
- Row survival after a rebuild, or any effect on the trained model.

**Box use:** I ran short re-simulations there, no training. For about a minute an analysis script overlapped the three-worker pool, so I went over your three-process limit. About 1 GB of temporary files remains in `/tmp/rev_data`. Scripts are copied to `scripts/data`; the main ones are `rd_a2.py`, `rd_a7.py`, `rd_a13.py` and `rd_resim.py`.
