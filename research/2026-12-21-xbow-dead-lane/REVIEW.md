# X-Bow on a lane whose enemy princess tower is down — decision review (2026-12-21)

Trigger: owner saw the agent play an X-Bow "against a lane that had no tower". Scope: review only, no behaviour
change (owner: research and review first). Data: run auto23 (28 Trophy Road matches, 85 X-Bows) + auto24 (2 so far),
decision logs, saved frames (4 fps), official battle log, IL_Replay_1115 human actions (local).

## Findings

1. **The agent saw the tower was down.** Every flagged decision has that enemy princess at hp 0 in `tower_frac`,
   and `LivePolicy.board` passes it to the model as `alive=False`. Frame check (auto23 m3 t158): the left enemy
   tower is rubble, index 4 = screen-left. Live and sim both label enemy towers in MY frame
   (`obs_contract._lane_of` after mirroring), so there is no L/R mirror bug. VERIFIED.

2. **How often.** 17 of 85 X-Bows (20%) went to my side of a lane whose enemy princess was already down; 31 X-Bows
   were played with at least one enemy princess down, so it is **55% of those** (16 same lane + 1 with both down).
   They go to the standard bridge spots (15.5, 19.5) / (2.5, 19.5), up to 3 times in one match (m7, m12).
   Enemy ground targets within X-Bow range (11.5 tiles) at placement: only 2 of 17 (an Inferno Tower the X-Bow
   then shot, an Ice Golem); 2 more had only a Bat (X-Bow does not hit air). From that spot the enemy King Tower
   is ~13.6+ tiles away: out of range. So ~15 of 17 were 6 elixir for no target. VERIFIED (logs + frames).
   - My first answer to the owner ("11 of 18 defensive") was wrong: it read the card from `hand[slot]`, but
     `decision.slot` is a deck slot, so several "X-Bows" were other cards. Corrected list uses the agent's printed
     `PLAY x_bow` lines.

3. **Humans almost never do it.** IL_Replay_1115, 6,552 player-matches with X-Bow. A lane counts as down from the
   first time that player deploys a troop/building in the enemy half on it (only possible once the tower fell;
   lower bound on knowledge). X-Bows after that: 196 own half other lane (71%), 61 pocket (22%), 20 own half same
   dead lane (7%). Agent: 52-55% same dead lane, 3% pocket. VERIFIED (script in this folder's notes below).

4. **The model, not the input.** Offline replay of the 29 X-Bow decisions with exactly one enemy princess down
   through the same checkpoint (`xbow_counterfactual.py`; top cell = played cell 29/29). Mean X-Bow cell mass:

   | region | as seen (tower dead) | dead tower set alive |
   |---|---|---|
   | my half, dead lane | 0.375 | 0.452 |
   | my half, live lane | 0.395 | 0.512 |
   | pocket of dead lane | 0.107 | 0.017 |
   | enemy half, live lane (not deployable) | 0.123 | 0.019 |

   The model reacts to the tower (pocket mass x6) but its lane choice in my half stays ~50/50, i.e. it learned the
   two standard X-Bow spots and barely conditions the lane on which enemy tower is alive. Likely cause: few
   training rows (humans place ~278 X-Bows after a proven dead tower in 6.5k player-matches). INFERRED.
   It also puts 12% on enemy-half cells of the live lane, where deploying is not legal. VERIFIED (mass), effect on
   taps not checked (never the top cell here).

5. **Separate perception bug: enemy King Tower HP misread as 484.** In 13 of 28 matches the enemy king reads
   exactly 484 (frac 0.10) for the rest of the match — a full 4824 with a dropped digit (the bar appears once the
   king is activated). The model believes the king is at 10%. Not the cause of finding 2 (13 of 17 dead-lane
   X-Bows had the king read correctly; fixing 484 -> full changes the X-Bow mass by <1 pt), but it is fed to every
   decision. VERIFIED (raw `tower_hp`).

## Options (owner decides; nothing implemented)

- **A. Leave it.** Cost ~0.6 wasted X-Bows per match where a tower falls.
- **B. Narrow live guard.** Only when the chosen X-Bow cell is on my side of a dead lane AND no enemy ground unit
  is within 11.5 tiles: re-pick the model's own best cell among (live lane my half, dead-lane pocket). Keeps the
  2/17 real defensive uses. Needs offline replay on auto23 before going live.
- **C. Training fix.** Up-weight rows with an enemy princess down (human answer: 71% other lane, 22% pocket) or an
  RL/sim objective; slower, fixes the cause.
- **D. Fix the 484 king misread** (plausibility: a king read that drops below the last read by >80% in one step,
  or a 3-digit read when the tower max is 4-digit, is rejected). Perception fix, independent of A-C.
