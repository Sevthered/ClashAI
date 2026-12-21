# R3: what the project is missing that hurts how the agent plays real matches

Date: 2026-12-21. Branch `live-bridge-capture-control`, checkpoint `models/gen_sweep_d256x4_s0.pt`.
Read-only review: this file is the only file changed. Builds on R1 (code) and R2 (train-vs-live inputs). It does not
repeat their findings or the known issues in the brief.

## Evidence base

| What | How | Size |
|---|---|---|
| Live matches | `ranked{1..8}.jsonl` (match 1 excluded where its inputs differ); frames `frames_r6`, `frames_r8` | 2,611 decisions, 329 accepted plays |
| Human X-Bow 3.0 reference | `data/gen/xbow30_ft_ws80.npz` (the fine-tune set: 4,922 replays, 4,967 X-Bow sides, 447,226 rows) | 226,192 play rows |
| Human ability presses, leagues, players | `data/il_replay_1115/{actions,replays}` filtered to the fine-tune's replay tags | 2,330 replays found locally |
| Model heads on live states | Each logged read rebuilt through `LivePolicy.board` → `GenPolicy.row`, forward pass; elixir and opponent elixir swept on 257 sampled live states | 7 matches |
| Simulator sweep | `search_s0 --arms plain --opps gen --learner-deck <X-Bow 3.0> --forms-mode deck --record-plays`, `ROYALE_RUNTIME=unpinned-linux`, paired seeds (same seed = same opponent deck and side) | 120 seeds each for tau 0.35 and 0.65; 40 for the other arms; 80 opponent decks |

Scripts (session scratchpad, not durable): `/private/tmp/claude-502/s/152130858851/scratchpad/{human_stats,live_stats,hazard,heads,sens,sens2,simsum2}.py`,
`run_arm.py`, `sweep*.sh`.

## Headline numbers: live bot against the humans it imitates

| Measure | Human X-Bow 3.0 (training set) | Live bot (ranked 2–8) | Sim bot, tau 0.35 | Sim bot, tau 0.65 |
|---|---|---|---|---|
| Elixir at play (mean) | **6.86** | **4.02** | 4.85 | 6.80 |
| Elixir left after the play (mean) | ~4.2 | **1.76** | n/a | n/a |
| Share of time at ≤ 3 elixir | 28% | **63%** | n/a | n/a |
| Share of time at ≥ 6 elixir | 44% | **13%** | n/a | n/a |
| Time leaking at 10 elixir | 1.3% of wait rows | 0 s in every match | n/a | n/a |
| Plays per minute, 1x / 2x | 8.0 / 15.7 | ~10 / ~20 | 13.4 overall | 11.5 overall |
| Mean card cost played | 2.71 | 2.26 | n/a | n/a |
| X-Bows per match | 4.41 (98% of sides play one) | **1.0** (0 in 2 of 7) | 3.92 | 5.16 |
| Tesla / Fireball share of plays | 10.5% / 6.6% | 8.5% / 3.6% | 3.7% / 4.0% | 5.5% / 3.7% |

The bot is not short of plays. It plays *more* often than humans, at lower elixir, with cheaper cards, and never
banks the 6 elixir an X-Bow needs.

---

## Findings, ranked by expected impact on win rate

### 1. HIGH: the gate fires far too early for this checkpoint, so the bot starves itself of elixir. One cause behind two known issues ("X-Bow under-used" and "spends on cheap cards"). **VERIFIED** (mechanism, live and data); the win-rate gain is **SUSPECTED** (positive direction in the simulator)

**What is wrong.** `live_decide` plays when `sigmoid(gate) > tau` with tau 0.35 (`agent.py:469`, `e1_eval.py:374`).
That threshold is applied every 0.5 s to a gate trained at a 50.6% play base rate. `dataset.build_replay` keeps
every play row but only one wait row per 80 ticks (`wait_stride 80` = 4 s, `xbow30_ft_ws80.json`), so the gate's
odds are inflated about 8× compared with a 0.5 s decision step. D4 (`D4-training-method.md:126-131, 432-433`)
prescribed the fix: "Correct the gate logit by log(1/k) at inference". It never reached the live player or `live_decide`.
TAU_PLAIN 0.35 dates from the `gen_v1` checkpoints. `decision_options.gate_rate` hard-codes 2 s wait rows
(`WAIT_STRIDE_S = 2.0`, `decision_options.py:405`), so those checkpoints used `wait_stride 40`. A ws80 gate has
2× the odds of a ws40 gate at the same state, so tau 0.35 here behaves like tau ≈ 0.21 did on a ws40 gate
(stride: **VERIFIED** for this checkpoint; the gen_v1 stride is **SUSPECTED** from that constant).

**Evidence.**
- *Per-decision firing rate against the human play rate.* At 2–5 elixir the live bot plays on 19–22% of decisions
  that have an allowed card. The human rate per 0.5 s at the same elixir is 6–11%: plays ÷ (plays + 8 × waits) by
  elixir level in the training set (2: 5.8%, 3: 8.8%, 4: 11.0%, 5: 11.4%). Humans pass 9% only at 9–10 elixir
  (31%, 46%).
- *The card head already wants the X-Bow.* On 257 live states, with elixir set to each level and the X-Bow in hand,
  the card argmax is the X-Bow 0% of the time at ≤ 3 elixir, 25% at 5, 37% at 6 and 45–50% at 7–9. Only 26 of 319
  live plays (8%) differ from the hand-only card argmax, so affordability substitution is not the cause. The X-Bow
  sits in hand on 76–95% of decisions. The bot almost never reaches the elixir at which the model picks it.
- *The gate tracks elixir well; only the cut-off is wrong.* On the same states the mean p is 0.14 at 2 elixir,
  0.27 at 4, 0.38 at 6, 0.53 at 8 and 0.78 at 10. Tau 0.35 is crossed at about 5–6 elixir on average, and the
  0.5 s cadence gives every state several tries. Share of live states over tau, by elixir:

  | tau | 3 | 4 | 5 | 6 | 8 | 9 | 10 |
  |---|---|---|---|---|---|---|---|
  | 0.35 | 0.20 | 0.31 | 0.41 | 0.53 | 0.71 | 0.96 | 1.00 |
  | 0.55 | 0.08 | 0.13 | 0.21 | 0.28 | 0.51 | 0.74 | 0.96 |
  | 0.65 | 0.04 | 0.09 | 0.13 | 0.17 | 0.38 | 0.64 | 0.83 |

- *Frame.* `frames_r8/f_000005997578.jpg` (t≈1:44): 1 elixir, with X-Bow, Fireball, Archers and Tesla in hand,
  just after a cheap cycle.
- *Simulator sweep*: X-Bow 3.0 with forms, against the frozen gen opponent on 80 census decks, paired seeds:

  | Arm | n | Win | Paired Δcrowns vs tau 0.35 (95% CI) | Plays/min | Elixir at play | X-Bow per match |
  |---|---|---|---|---|---|---|
  | tau 0.35 (live today) | 120 | 0.54 | 0 | 13.4 | 4.85 | 3.92 |
  | tau 0.50 | 40 | 0.60 | +0.25 ± 0.55 | 11.9 | 5.69 | 4.70 |
  | **tau 0.65** | 120 | **0.62** | **+0.20 ± 0.25** | 11.5 | **6.80** | **5.16** |
  | tau 0.80 | 40 | 0.23 | −0.88 ± 0.54 | 9.1 | 8.36 | 3.42 |
  | hazard decode (stride patched to 4 s) | 40 | 0.23 | −0.62 ± 0.54 | 10.4 | 7.40 | 4.22 |

  Tau 0.65 reproduces the human elixir economy almost exactly (6.80 vs 6.86) and the X-Bow rate (5.2 vs 4.4). It
  wins 8 points more often; the crown gain is positive but its CI still touches 0 at n = 120. There is a cliff above
  0.7: at tau 0.8 the bot reacts too late. The sampled hazard decode loses badly. Random timing delays defence, so
  do not ship `--gate-decode hazard`.
- *The live gap is larger than the sim gap.* At the same tau 0.35, live places 1.0 X-Bow per match and the
  simulator 3.9. Live states carry fewer enemy bodies and a noisier opponent-elixir estimate (finding 6), and both
  push p up at low elixir. So the live gain from raising tau is likely larger than the simulator shows (**SUSPECTED**).

**Fix (cost: none to test).** Play the next ranked block at `--tau 0.55` (the flag exists, no code change). That is
below the simulator optimum, because live p runs a little lower at high elixir: 0.74 of 9-elixir states clear 0.55,
against 0.64 at 0.65. Success criteria from the logs: elixir at play ≥ 6, X-Bows per match ≥ 3, leak time at 10
under 5% of the match. Then try 0.6 and 0.65. Later (½ day): make the correction explicit, `logit − log(k)`, with
k = wait_stride ÷ decide_every read from the checkpoint's data meta. Pair it with a threshold, not sampling, so a
future ws40 or ws10 checkpoint does not silently change the bot's tempo. Also fix the 2 s constant in
`decision_options.gate_rate`, which is wrong for every ws80 checkpoint.

### 2. HIGH (it hides finding 1 and others): the simulator gate does not test the deck, forms, tau or opponent that live uses. **VERIFIED**

- `search_s0` defaults: `--learner-deck` = icebow, `--forms-mode base` (no evo Tesla, evo Archers or hero Knight),
  `--gen` = the `gen_v1_s0` path (absent on this machine), tau 0.35, and the opponent is the same policy family with
  the same eager gate (`TAU_OPP 0.27`). `live_cfg` turns every noise source off (R2).
- An over-spending bot playing an over-spending copy of itself looks even (tau 0.35: 54%). Nothing in the eval
  compares the bot's economy with a human's, which is why a 4.0 against 6.9 elixir-at-play gap went unseen until
  live.
- **Fix (cost: ~1 h).** Add one "live preset" (a shell wrapper or a `--preset xbow30_live` that sets
  `--learner-deck Xbow,Tesla@evolution,Knight@hero,Archer@evolution,Fireball,Skeletons,ElectroSpirit,Log
  --forms-mode deck --record-plays` and the live tau). Print three human-referenced numbers next to W/L: elixir at
  play (human 6.86), X-Bows per match (4.41), plays per minute by phase (8.0 / 15.7 / 19.2). Make it the gate before
  any live block. Add an opponent at the human tempo (`--opp-tau` about 0.6, `--opp-decide-every`) so that
  over-spending is punished as a human would punish it.

### 3. HIGH for interpreting results, not fixable in code: the account plays Trophy Road at about 4,000 trophies, two tower levels under its opponents; the model was trained on Path of Legends top players at even levels. **VERIFIED**

- `frames_r6/f_000004776348.jpg`: the home screen reads "Road to 5000", 4021 trophies. `frames_r8/f_000005997578.jpg`:
  the opponent has 4082 trophies. My princess towers carry a level 9 badge (max 2,534 HP); the opponent's read
  3,052 (level 11) or 2,908 in all 5 matches that read an enemy tower. My Knight's health bar shows level 9. The
  king/princess ratio of 1.90 in R1 #7 is a level 11 king over level 9 princesses.
- The training replays are 99.5% Path of Legends: Ultimate Champion 1,839, Royal Champion 478, Grand Champion 2, of
  2,330 found locally. Unit tokens carry no level. The model's sense of an even trade (Log against Goblin Gang,
  Fireball against Musketeer, Tesla against Hog, a tower shot count) was learned at even levels and is wrong by two
  levels here. Opponents at 4k trophies also play other decks, and play them differently, from the Ultimate Champion
  meta.
- **Impact.** Large on the absolute win rate; the 5–3 record was earned with this handicap. A fix is the operator's
  choice of mode (memory: "operator decides game mode"), not code.
- **Fix (cost: small).** Log both sides' tower max HP, or level, per match: it is already in `reads.tower_hp`, so
  compute it at match end. Win rates are not comparable across level gaps without it. For the sim, run
  `--live-levels` with this account's levels (9 for cards and princess towers, 11 for the king) to see which
  interactions flip.

### 4. MEDIUM: the wait head ("which card the human is saving for") is computed and thrown away; there is no hold for the X-Bow. **VERIFIED** (unused); gain **SUSPECTED**

- `GenPolicy.heads_t` (`e1_eval.py:976-990`) returns only gate and card. The trained `wait` pointer over the 8 deck
  cards (`model_gen.py:560-568`, val top-1 0.49) never reaches a decision. On the 319 live plays its argmax was the
  X-Bow 54 times (17%), and each time the bot played something else.
- After finding 1 this matters less: at tau 0.65 the sim already banks for the X-Bow. A targeted rule is still
  cheap. If the wait argmax is an unaffordable card in hand, the X-Bow among them, play only above a higher tau, or
  only a card that leaves enough elixir to afford it within N seconds. Cost: about 30 lines in `live_decide`, plus a
  sim arm to check it.

### 5. MEDIUM: the human data is one player. **VERIFIED** for the local half; **SUSPECTED** for the rest

- All 2,330 X-Bow 3.0 replays in `data/il_replay_1115` share one `requested_player_tag` (1,266 wins, 1,064 losses),
  so the fine-tune's local half imitates a single Ultimate Champion X-Bow main. The other 2,592 replays come from the
  parent dataset, which is not local, so its spread is unmeasured.
- Risks: one player's habits, including mistakes, become the policy. The value labels are that player's results.
  Opponent behaviour comes from one ladder band.
- **Fix (cost: 1 h to measure).** Count the distinct players behind the parent-corpus X-Bow sides. If the data is
  heavily concentrated, cap rows per player or weight by player before the next fine-tune.

### 6. MEDIUM-LOW: the gate leans on opponent elixir, and the live estimate sees under half the opponent's plays. **VERIFIED** (sensitivity); adjacent to the known recall issue

- On the same live states, mean p is 0.30 with opponent elixir 0, 0.24 at 3, 0.19 at 6 and 0.14 at 10. Training
  fed the true value (R2).
- The live counter detected 16–32 opponent plays per match. Humans make about 45. Its mean estimate (5.42) is close
  to training's (5.89), so the error is per moment, not a bias. A missed opponent push leaves the estimate high, so
  the bot waits; a missed spell does the reverse. Swings are worth up to ±0.08 of p, about the tau 0.35/0.5 gap.
- **Fix.** Covered by the recall work already planned. Until then, the
  `--no-opp-counter` prior (5.8) is a valid ablation for one block.

### 7. LOW-MEDIUM: the Knight hero's ability is never pressed. **VERIFIED**

- Humans with this deck press an ability 0.55 times per match; 38% of the 2,253 local X-Bow 3.0 sides press at least
  once (`activate_ability` rows). The live player has no ability-button reader or tap (no "abilit" or "hero" in
  `pipeline/live/`). Replay re-sim drops presses (D6 §3), so the model never saw one.
- RoyaleSim loads the hero Knight with a button (`ability_deployments {'Knight': 10}` per match). The calibrated L70
  `--ability-policy v2` rule pressed **0** times in 80 matches, and win rates with and without it are equal
  (0.53 vs 0.54; 0.62 vs 0.62). There is no evidence of value yet.
- **Fix.** Defer. If wanted: a fixed rule (press when the Knight is within about 2 tiles of at least 2 enemy bodies
  attacking my X-Bow or a tower and elixir covers the cost), validated in the sim first. Cost: 1–2 days, including
  reading the button on screen.

### 8. LOW: inputs that both training and live lack, so there is no shift, but there is a blind spot. **VERIFIED** (by code)

- **Evolution charge.** The form input is the decked form (`evo`) for every Tesla and Archers play
  (`dataset_gen.py:293-302`, `agent.py:167`). The engine and the game evolve only every Nth play, and the game shows
  the charge on the card. The model cannot plan an "evo Tesla next" defence.
- **King tower activation.** No king-active flag in the obs contract (`obs_contract.py` SCALAR_FEATURES). Pulling a
  Hog or Royal Giant into the king with the Tesla or Log, which X-Bow players do, cannot be learned as a goal.
- **Value head.** Val accuracy 0.529 against a 0.524 win base rate (`final_gen_sweep_d256x4_s0.json`), so it has no
  signal. It is correctly unused; do not build search or tau scheduling on it.

## Checked and found sound (gameplay level)

- **Placement legality after a tower falls.** 12 troop plays into the enemy half after enemy princesses fell
  (matches 2, 3, 7) were all accepted, at the pocket and centre cells. 0 refused plays in 329.
- **X-Bow placement.** 7 of the 8 live X-Bows (matches 1–8) sit on the human lock tiles (2.5 or 15.5, 19.5). The human top cells are
  (15.5, 19.5) with 7,399 plays and (2.5, 19.5) with 6,809. One was a defensive centre X-Bow at t=22.
- **Phases.** Double elixir and overtime need no special handling. The over-play ratio is the same in every phase
  (1x ~10 vs 8.0 per minute, 2x ~20 vs 15.7), so finding 1 covers it.
- **Anti-stall.** Off, and irrelevant: the bot never stalls.
- **Card head.** It is consistent with the human mix once elixir is available (sim tau 0.65 mix: Archers, Electro
  Spirit, Skeletons and Knight about 17% each, X-Bow 13%; human 15%/16%/16%/14%/10%).

## What to do next, in order

1. **Next ranked block at `--tau 0.55`** (no code). Read elixir at play, X-Bows per match and leak time from the log
   (`live_stats.py`). Targets: ≥ 6, ≥ 3, < 5%. Then 0.6 and 0.65. Stop below 0.7: the sim falls off a cliff there.
2. **Log the level gap per match** (tower max HP on both sides) so that win rates can be compared; 10 min.
3. **Live preset for `search_s0`** with the human-referenced economy numbers, and a human-tempo opponent arm, as the
   gate before every live block (~1 h). Re-run tau 0.55/0.6/0.65 there with `--live-levels` at this account's
   levels.
4. **Make the gate correction explicit**, `logit − log(wait_stride ÷ decide_every)` from the checkpoint meta, and fix
   `decision_options.WAIT_STRIDE_S` (½ day). This matters before the X-Bow fine-tune lands, if its `wait_stride`
   differs.
5. **Wait-head X-Bow hold**, only if step 1 still leaves fewer than 3 X-Bows per match (~½ day, sim first).
6. **Measure player concentration in the parent corpus** before the next fine-tune (1 h).
7. Defer the hero ability, the evo charge and king activation until 1–5 are done.
