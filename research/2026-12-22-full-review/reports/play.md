# How the agent plays vs strong humans with the same deck

**Core fault:** the fixed gate threshold (tau 0.65) makes the agent sit still on quiet boards. It then plays at about twice the human rate once an enemy crosses the river. So it is short of X-Bows and short of elixir when the real attack comes.

**Data**
- **Agent:** auto23, 24, 26 and 27 = 53 matches (29 W, 23 L, 1 D). auto25 is excluded.
- **Humans:** 2,791 player-matches with exactly this deck, at top ranks, from the real action files.
- **Human board context:** `xbow30_ft_ws80.npz`, used mainly before 120 s. Rows using it are marked (npz).
- **Statistics:** brackets are 95% intervals, resampling matches.
- **Coordinates:** tiles from the top-left; y 17+ is my half. Example times are match seconds; frame names are host milliseconds.

## Findings

**1. It almost never plays the X-Bow at 6-7 elixir on a quiet board. VERIFIED**
- Setting: X-Bow in hand, no enemy past y 13, 20-120 s (npz).

| | Human | Agent |
|---|---|---|
| X-Bows per second in that state | 0.024 | 0.002 [0, 0.006] |
| X-Bows expected / played in the agent's 603 s there | about 14 | 1 |
| First X-Bow | 50 s | 71 s [56, 88] |
| No X-Bow in the first 120 s | 7.5% | 31% (40% in auto24/26/27) |
| X-Bows in 0-180 s | 3.35 | 2.47 [2.14, 2.80] |

- From 30 to 120 s it holds X-Bow plus 6 elixir about as long as humans (15.5 s vs 16.7 s), but plays it at half the rate (0.036 vs 0.079 per second). So "not affordable" is not the whole reason.
- **Example:** auto26 m3, 44-52 s, `f_000025392305` onward. Elixir goes 6 to 8 with X-Bow ready, gate 0.01-0.24, then Archers at 9.
- **Cause: the decision rule, not the model.** Over 1,198 such reads the median gate is 0.12, the 99th percentile 0.50, and one read passes 0.65. With waits sampled every 4 s, the human rate here maps to a gate of about 0.14, so the model looks calibrated. A gate of 0.65 means "act only where humans play at least 0.32 times per second".
- **Next:** test a gate that accumulates or samples the play rate, in the simulator with `CALIBRATED` noise. Do not simply lower tau: 0.35 scored 52.5% against 62.5% at 0.65 in the clean panel.
- This state explains about 0.26 of the missing 0.76 X-Bows per match between 30 and 120 s.

**2. It over-reacts at the river, then faces the big threat poor. Rates VERIFIED, link to finding 1 INFERRED**

| | Human | Agent |
|---|---|---|
| Plays per second, deepest enemy at y 17-19, 3-9 elixir, before 120 s (npz) | 0.21 | 0.45 |
| Same at y 19-21 | 0.21 | 0.41 |
| Same with no enemy seen | 0.03 | 0.01 |
| Mean elixir when playing (npz; agent read + 0.5) | 7.06 | 5.96 |
| Elixir when a big threat first appears | 6.27 | 5.22 [4.89, 5.56] |
| Under 3 elixir at that moment | 11% | 23% [17, 29] |

- **Example:** auto27 m8. At 76-83 s it spends Skeletons, Tesla and Knight on one Valkyrie. The Balloon arrives at 0 elixir and the tower goes from 70% to 16%.
- **Cause:** the same threshold; plays bunch at the first "hot" read.
- **Next:** same experiment as finding 1. Track "elixir when a threat appears" as a live measure.

**3. It waits with a playable answer while the tower dies. VERIFIED; no human equivalent measurable**
- 28% of princess HP lost in auto24/26/27 fell after 3 s of waiting with something affordable: 12% with Knight, Archers or Tesla, 16% with only cheap cards. Median gate for the first group: 0.33.
- On average it is not slower than humans near the tower. The problem is the tail: a gate stuck at 0.4-0.6 never fires.
- **Example 1:** auto27 m5, 195-199.5 s, sudden death, `f_000029030850` to `f_000029035380`. Elixir goes 4 to 7 with Knight, Tesla and Fireball lit, gate 0.18-0.57. The tower falls from 633 to 0 and the match is lost. The unit hitting the tower was mostly unread.
- **Example 2:** auto24 m5, 96.5-101.5 s, Knight affordable throughout.
- **Cause:** threshold, plus missed reads of units standing at the tower.
- **Next:** include in the finding 1 test. Count tower HP lost while waiting.

**4. It does not play for the tiebreak. VERIFIED in one match**
- **Example:** auto26 m5. At 300 s my lowest tower had 482 HP and theirs 558, so it lost by 76.
- Fireball was playable at 292.5-293.5 s (`f_000026200923`) and does 144 to a tower in our logs. It played Tesla, then Archers.
- Humans play 1.26 Fireballs per match in 275-300 s, 75% of them deep in the enemy half. The agent has only 3 such matches (0.33).
- **Cause (INFERRED):** training. Late rows have unreliable tower HP.
- **Next:** put a "last 10 s, spell the lowest tower" option to the owner.

**5. It rarely Fireballs support troops. VERIFIED**
- Within 8 s of a Witch, Wizard, Musketeer, Magic Archer and similar, with Fireball in hand and 4+ elixir: human 30% (n 3,701), agent 12% [6, 19] (n 69, 33 matches). Witch alone, at any elixir: 29% vs 7%.
- Only correctly named units count here, so wrong names do not explain it.
- **Example:** auto27 m1, 25-31 s. Witch read, Fireball in hand, 6-9 elixir; it plays Knight, then X-Bow, and loses that tower.
- **Cause:** most likely the model. **Next:** compare its card ranking on human Witch rows.

**6. Tesla goes down late and too central against Hogs. Position VERIFIED, delay INFERRED**
- Tesla offset toward the Hog's lane: human 2.13 tiles (n 1,083), agent 0.38 (n 21).
- First answer to a Hog: human 1.9 s after the play. The agent decides 1.3 s after its first read, plus the known 1.2-1.9 s to land, so roughly 1 s later.
- **Examples:** auto24 m5 (88 s) and auto26 m4 (147 s). The Tesla never reaches the Hog.
- **Cause:** timing, plus a cell learned for on-time placement. The guard also aims at 2.5 tiles off centre within a radius of 3, which allows dead centre.
- **Next:** shift the target toward the lane when the Hog is already past y 16.

**7. Two rules hurt in specific losses. VERIFIED**
- **Win-condition guard:** it forced Knight against Royal Hogs twice in auto26 m1. At 141.5 s (`f_000024919920`) Tesla was affordable. Humans answer Royal Hogs with Tesla 52%, Log 45%, Fireball 34%, Knight 22%.
- **Barrel rule:** false alarm in auto27 m1 at 38 s. The Log went behind the right tower, where no barrel came, while the left tower fell. This was before the new launch rule became the default.
- **Next:** make the guard prefer Tesla for Royal Hogs. Check that 38 s case against the launch rule.

**8. Some Fireballs are aimed between the King and a princess tower. VERIFIED**
- Spot (6.5 or 11.5, 5.5): agent 9 of 94, human 0.2% of 9,483.
- In four of the nine that princess tower was already down (for example auto24 m3 at 171 and 203 s).
- **Cause:** the model. **Next:** check whether training towers wrongly marked dead produce this cell.

**9. The Log is moved back by our aiming rule. VERIFIED; benefit unknown**
- Logs at the bridge (y 17-18.5): human 54%, the model's own choice 51%, after `log_aim_y` 31%. The rule moves 49% of non-barrel Logs.
- **Next:** measure hits with and without the move before changing it.

**10. Card levels are not the main reason for losses. VERIFIED**
- Opponent minus my average card level: -0.11 in wins, +0.01 in losses (difference CI -0.32 to +0.10).
- Real fixed handicap: my princess towers are level 9 (2,534 HP) against level 11 (3,052) in almost every match, 17% less HP. Electro Spirit is level 8, Skeletons 9.
- Opponents leak 9.5 elixir per match against our 1.5, so floating is not a fault. About 55% wins with that advantage is weak.

## Heat-map summary, 0-180 s

| Card | Per match, human / agent | Elixir at play, human / agent | Main place difference (human vs agent) |
|---|---|---|---|
| X-Bow | 3.35 / 2.47 | 8.5 / 8.7 | (2.5, 19.5): 67% vs 94%; centre spots 17% vs 4% |
| Tesla | 3.13 / 3.55 | 7.8 / 6.6 | (9, 21-22): 31% vs 54% |
| Fireball | 1.69 / 1.51 | 7.4 / 6.1 | enemy half 52% vs 38%; y 17-21 18% vs 38% |
| Knight | 4.57 / 5.45 | 7.1 / 5.9 | back 15% vs 4%; bridge 46% vs 61% |
| Archers | 5.02 / 5.47 | 7.7 / 6.4 | back centre 38% vs 26% |
| The Log | 3.42 / 3.98 | 6.3 / 5.2 | y 27+: 5% vs 22% (barrel rule) |
| Skeletons | 5.10 / 5.76 | 6.2 / 5.2 | (3.5, 17.5): 7% vs 21% |
| Electro Spirit | 4.95 / 5.63 | 6.3 / 5.3 | bridge 38% vs 54% |

**Sequencing**
- Back-line plays after 30 s: 3.1 human, 1.6 agent.
- Card pairs within 3 s: 37 vs 44 per 100 plays. Knight or Skeletons with X-Bow is about a third as common as in human play.
- Elixir spent in the 10 s after an X-Bow: 3.5 vs 4.8.
- First play: cheap spirit or Skeletons at the back in 70% of matches; humans lead with Archers at the back (37%).

## Losses: the exchange that cost the first tower

| Match | Exchange | Main class | Also |
|---|---|---|---|
| auto24 m1 | 36-47 s, Mini P.E.K.K.A + Skeleton Army | wrong place (central Tesla) | elixir 1-2 |
| auto24 m5 | 88-102 s, Hog + Firecracker | late, Knight held 5 s | Tesla out of reach |
| auto24 m7 | 90-96 s and 116-126 s, Mini P.E.K.K.A, then Barbarians | not enough elixir | Archers instead of Fireball |
| auto26 m1 | 13-25 s and 141-150 s, Royal Hogs | guard interference | tower left at 3%; lost on the final count |
| auto26 m4 | 77-84, 101-110, 146-154 s, Hog twice, Witch | not enough elixir | Tesla late and central |
| auto26 m5 | 143-155 s, Royal Giant; tiebreak at 300 s | late, waited at 2-5 elixir | Fireball not used |
| auto26 m7 | 76-88 s and 109-116 s, Mega Knight, then Recruits | not enough elixir (0-1) | |
| auto27 m1 | 31-41 s, Witch + Mini P.E.K.K.A | not enough elixir (X-Bow into the push) | false barrel Log |
| auto27 m2 | 37-42 s barrel; 63-75 s Balloon | wrong card (Skeletons at back, Knight, with 7 elixir) | no Log in hand |
| auto27 m5 | 127-133 s and 195-200 s | late, answers in hand | attacker unread |
| auto27 m7 | 40-48 s barrel, then Spear Goblins | unseen (barrel in flight; no Log or Spirit in hand) | elixir 1-2 |
| auto27 m8 | 78-97 s, Balloon | not enough elixir | barrel at 43 s not flagged |

**Count:** not enough elixir 5, late 3, wrong place 1, wrong card 1, guard 1, unseen 1. Wrong name and outlevelled: 0 as the main class, though wrong names appear in most exchanges. The classes are my judgement from about 1 frame per second and the decision log.

## Not checked
- **Tower state:** one tower down, ahead or behind, against humans. Human tower state is not reliable enough.
- **Overtime:** only 3 agent matches reach the last seconds.
- **Rare threats:** golem, miner, minions and enemy X-Bow had too few agent cases. P.E.K.K.A (14), Giant (7) and Royal Giant (7) are too thin to conclude from.
- **X-Bow into a known counter:** I saw no excess in the board-state rates, but did not test it card by card.
- **Reader effect:** the agent's "quiet board" includes missed enemies, since the reader sees about 65%.
- **Comparison limit:** humans are top players with level 16 cards against stronger opponents.

I re-ran the human dead-lane figures with the board side taken from `data_i`: 72% other lane, 21% pocket, 7% dead lane, so the wiki numbers hold.

I changed nothing in the project. Scripts and contact sheets are in `scripts/play`.
