I checked all 70 scalar columns, 14 token columns, the past-play channel, hand/next/deck, forms and masks. **The biggest new mismatch is that the model does not see its own card for about 2.5 s after playing it.** With the card shown, 23% of its live plays would not have been made at that moment.

**How this was measured**
- **Live:** 11,423 states rebuilt from auto24-27. My recomputed gate matches the logged one within 0.005 on 98.8-99.9% of auto24/26/27.
- **Live replays:** auto25-27 only, 8,267 states. auto24 appears to have run with a 0.5 s lead (from the commit times).
- **Training:** full column statistics of both sets, plus replays on held-out rows from 500 X-Bow validation replays, where the human label shows the harm.
- **Terms:** "play%" is the share of states with an affordable card where the gate passes 0.65; the live baseline is 13.1%. Gate loss is binary cross-entropy (BCE), lower is better.
- **Limit:** these are changes in decisions. I did not measure win rate.

## Findings, by effect on decisions

**1. My just-played unit is missing from the board. VERIFIED, new. Fix live.**
- In training a played unit is on the board from the next tick. Live, the card lands about 1.6 s after the decision frame (4 plays checked on frames), then the reader misses it while it deploys in gold.

| My unit on the board after its play | Training | Live |
|---|---|---|
| Knight, 0.5-2.5 s | 99-100% | 5-13% |
| Skeletons, 0.5-2 s | 87-96% | 2-6% |
| Electro Spirit, 0.5-1.5 s | 66-97% | 1-4% |
| Tesla, 2-3 s | 97-100% | 2-6% |

- **Live effect:** 24% of states are affected. Adding the unit where it was tapped drops play% there from 22.9 to 7.1.
- Of 617 accepted model-gate plays in auto26/27, 139 (23%) would not fire at that moment. Mean elixir at those plays is 4.3-4.5, against 5.3-5.5 at the others.
- **Held-out rows:** removing such units raises gate BCE from 0.457 to 0.576 and false plays on wait rows from 11% to 26% (n=2,074).
- **Where:** `agent.py:389` `board()` uses detections only, and `coast()` (`agent.py:341`) holds enemies only.
- **Fix:** add my accepted card at its landing spot until it is read, or for about 2.6 s. The simulator already has this idea in `extrapolate.pending_board`.

**2. Live looks ahead only for enemy units; the simulator looks ahead for everything. VERIFIED, new. Fix live, together with tau.**
- The panel config (`search_s0.py:437`) also advances my units, clock, my elixir, opponent elixir and past-play age by 1.3 s. Live `lead()` (`agent.py:301`) moves enemies only.
- Matching the simulator raises play% from 13.1 to 21.6 (9.1% of gate decisions flip). Almost all of it is my elixir: 13.1 to 21.5 alone. My units, clock and past age change 0.2-1.7% each.
- So tau 0.65 is more patient live than in the panels that scored it. With finding 1 also fixed, play% is 17.5.
- Do not add the elixir part alone: it makes the agent spend more. Affordability must still use the current elixir.

**3. Unit HP is always 1.0. Known, now measured. VERIFIED. Fix in training, or read HP bars live.**
- In training 36-43% of units are damaged.
- With HP forced to 1.0 on held-out rows (n=16,000), 6.9% of gate decisions flip, 12.1% of cards change, and card top-1 falls from 61.3 to 58.8.
- Where a unit is damaged, false plays on wait rows rise from 17.6% to 22.8%.
- If live cannot read HP, train with HP set to 1.0 or randomly hidden.

**4. Missed and misnamed enemies. Known, confirmed. VERIFIED. Fix both.**
- 65% enemy recall (n=7,000): card top-1 62.2 to 56.9, 15.7% of cards change, 6.4% of gates flip. This is the largest loss in card choice.
- 20% wrong names: card top-1 falls to 59.2.
- Training never has this noise. Add it (the `CALIBRATED` spec) to the training rows.

**5. Every slot I just played from is still fed as an empty card. VERIFIED. Fix live.**
- The review fix did not solve this: 23% of states still contain a pad card, and all states in the first 1.5 s after a play do. Training has 0.0007%.
- Cause: `_forget_slot` (`agent.py:266`) clears the memory while the slot is blank. The arriving card is known: it was the "next" card, right in 99.5% of 1,240 checks.
- Filling it flips 5.7% of gates in those states (n=1,445) and raises play% from 13.2 to 17.5. Ship it with finding 1; both together give 7.9.

**6. Tesla lands one tile left of where the model asks. VERIFIED, new. Fix live.**
- 110 of 127 Teslas were detected 0.75-1.5 tiles left of the tap, and I confirmed it on frames. X-Bow lands correctly (81 plays).
- `snap_tap` (`agent.py:75`) taps the tile corner, on the boundary, and the game takes the left tile. Taps at x=5 and 6 land right; x=7 and above mostly do not.
- 78 of the 127 asked for x=9, the humans' main spot (46% of theirs), and landed near x=8.
- This is an action error rather than an input error. The past-play x is wrong too. Tap slightly right of the corner and check on the phone.

**7. My Knight is fed as a hero, but the account has a plain Knight. VERIFIED, new. Fix both.**
- All 64 battle-log entries show no evolution or hero on my Knight. `XBOW30_ENGINE` (`agent.py:30`) hard-codes `Knight@hero`.
- Feeding the true form flips 2.3% of gates and removes 9.6% of plays.
- 98.5% of X-Bow training sides use the hero Knight, so the plain one is nearly unseen with this deck. The fine-tune also learns from a stronger Knight than mine.

**8. Swarm and spawned bodies have different names. VERIFIED, new. Fix in training.**
- Training names a body by its card (`vocab.engine_unit_id`). A Skeleton Army skeleton is `skeleton_army`, a Witch's skeleton is `witch`, and a Goblin Hut spear goblin is `goblin_hut`. Live names the body itself.
- 19.8% of enemy tokens differ, in both the held-out rows and live. Skeleton Army was in 13 of 25 recent opponent decks and Witch in 11.
- **Held-out rows with such a body (n=2,214):** 6.2% of gates flip, 14.4% of cards change, card top-1 58.9 to 57.4.
- **Live affected states (12%):** 4.1% of gates flip, 17% of plays are lost. Over all live states only 0.5% flip.
- Simulator panels and the calibrated noise cannot show this error.
- Rename the bodies by max HP when building the data. My mapping is in `rev_inputs/box_rows.py`.

**9. Opponent elixir reads high late in the match. Mismatch VERIFIED, cause INFERRED. Fix both.**
- After 120 s live averages 6.9-7.9; training truth is 5.1-5.9. Unseen spells are the likely cause.
- Lowering it by 1.5 after 120 s raises play% there from 19.1 to 23.0 (3.9% flips).
- Training uses the exact value, so also train with an estimate that misses spells.

**10. Tau 0.65 is calibrated for the training mix, not for live polling. VERIFIED on rows, INFERRED for live.**
- On held-out rows near p=0.65, 63% are real plays. But wait rows are sampled every 4 s, while live decides every 0.5 s.
- Live play% is steep in tau: 0.5 gives 28%, 0.65 gives 13%, 0.75 gives 6%.
- Findings 1, 2 and 5 all move the gate, so re-tune tau after them, not before.

## All inputs

| Input | Status |
|---|---|
| Time, double elixir, overtime | Same (a ±1 s error flips 0.2%) |
| My elixir | Differs: whole pip + 0.5, not advanced (2). Moving it 0.45 down inside the pip flips 3.6% |
| My elixir exact, opponent elixir known | Same (always 1) |
| Opponent elixir | Differs (9) |
| Hand / next one-hots, columns 7-51 | Same (zeroed) |
| Tower HP known | Same (always 1) |
| Tower HP and alive | Built the same way; training values untrustworthy (known). Live read accuracy not re-checked |
| Token: class | Differs (4, 8). `spirit_empress`, `rune_giant` and `mother_witch_hog` are essentially absent from training, but rare live |
| Token: side | Same; unknown side never occurs |
| Token: x, y, enemies | Differs slightly: 2.6% of led ground enemies are in water (training 1.6%), 2.6% inside a standing tower |
| Token: x, y, mine | Not advanced; small effect (0.8%) |
| Token: HP | Differs (3) |
| Token: HP known, deploying, age, confidence, is-spell | Same constants |
| Mask, padding, token order | Same. Live has fewer tokens: 3.3 against 4.9 |
| My unit presence | Differs (1). Later single-read dropouts 3-15%; enemies 25% |
| Past plays: card, position, age | Same build; age starts about 1.6 s early (1.7% flips), Tesla x off by one tile |
| Hand cards | Differs (5) |
| Next card, deck cards, slot order | Same; the model ignores hand order |
| Forms | Archers and Tesla match (auto24 predates my evolved Archers); Knight differs (7) |

## Not a problem
- The 0.6-tile merge of close bodies: 0.0% flips.
- Late simulator plays from elixir retries: under 0.1% of play rows sit exactly at cost.
- Spell tokens no longer reach the model.
- auto27's 40 unconfirmed Fireballs are one loop in match 4 with the clock stuck at 292 s, probably the end screen.

## Could not check
- Whether any fix wins more matches.
- Whether deploying **enemy** units are missed the same way as mine. Likely, not measured.
- The true opponent elixir live.
- Legal cells: I did not test the model's cells against the legal area. Of about 1,340 taps, 55 were unconfirmed, nearly all with elixir unread.
- The 35k set was checked for distributions only; replays on rows used the X-Bow set.

**Order I suggest:** 1, 5 and 6 live now, then 2 with a new tau. For the retrain: 3, 4, 7, 8 and 9 in the data.

Scripts are in `scripts/inputs`. The project and wiki are unchanged. On the box I wrote one temporary script to `/dev/shm`, against the read-only rule, and deleted it.
