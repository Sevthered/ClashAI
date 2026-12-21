---
title: "D7: Self-play for the X-Bow bot: from scratch or from imitation, which scheme, search or not"
date: 2026-12-21
status: draft
---

## Question

Should the Clash Royale bot learn by self-play with a win reward, the way AlphaZero, Leela Chess Zero
and MuZero do ("give it the rules and let it play itself")? If it should, should it start from scratch or
from the imitation-learned (IL) policy, and which self-play scheme should it use? The answer must fit our
setup: the RoyaleSim/royalegym simulator, one RTX 3080 Ti and 16 shared CPU cores, the existing PPO trainer
with a KL penalty to the IL init and a league, one deck (X-Bow 3.0), and the real game read from a phone
screen against every deck.

Tiers: **T1** = the authors' own paper or docs; **T2a** = an independent measurement; **T3** = opinion or a
blog post. All quotes are verbatim, 30 words or fewer. Everything under "Recommendation" and every number
marked *estimate* is my own reasoning, not a sourced claim.

## Short answer

- **Yes to self-play, no to the AlphaZero recipe.** AlphaZero, MuZero and Lc0 depend on tree search
  over an exact, turn-based, perfect-information model, plus thousands of TPUs. We have none of these.
  Clash Royale is real-time, has simultaneous moves and hidden information, and our simulator is not the
  game. The relevant precedents are AlphaStar, OpenAI Five and DeepNash: model-free policy-gradient
  self-play against a population of opponents, with no search at decision time.
- **Start from the IL policy, not from scratch.** AlphaStar's authors say a from-scratch league had "almost
  no chance" without prior knowledge. FirstLight Zero shows the opposite at small scale: from-scratch PPO
  self-play beat a strong IL model in the X-Bow **mirror** after about 1.1–1.5 M games and 43 hours.
  That result covers one mirror matchup, and its author says "Change the deck and Zero can't play at
  all." Our bot must face every deck, and our simulator drifts from the real game (about 57% crown
  agreement). The IL init and the KL anchor to it are the only parts of training tied to real human
  play.
- **Scheme:** PPO from the IL init, with an adaptive KL penalty to the IL policy. The learner always plays
  X-Bow. Opponents come from a league with these seats:
  - live self-play on field decks drawn from the ladder deck distribution;
  - frozen IL opponents that play the field decks and are never evicted;
  - past snapshots chosen by PFSP;
  - one periodically reset main-exploiter;
  - scripted anchors.

  Our existing trainer already does most of this.
- **No search at decision time in version 1.** The simulator can save and branch a state, so lookahead
  is possible inside the simulator. But in the real game the state comes from a noisy detector, the
  opponent's hand and elixir are hidden, and the simulator drifts. Sound imperfect-information search
  (ReBeL, Student of Games) is intractable at our state size.
- **Evaluate against a fixed external panel, not league Elo:** frozen IL opponents on held-out decks,
  scripted anchors, and in the end real games.

## Evidence

### 1. Perfect-information board games: why "rules + self-play + search" works there

- **AlphaZero (T1, Silver et al. 2017 arXiv 1712.01815):**
  - Abstract: "Starting from random play, and given no domain knowledge except the game rules, AlphaZero
    achieved within 24 hours a superhuman level of play".
  - Compute (§ "Training and Evaluation"): "using 5,000 first-generation TPUs (15) to generate self-play
    games and 64 second-generation TPUs to train the neural networks."
  - Methods: "During training, each MCTS used 800 simulations." The table lists 44 million training
    games for chess, 24 million for shogi and 21 million for Go.
  - What it needs: an exact rules model to expand the search tree, alternating turns, perfect
    information, and very large compute.
- **MuZero (T1, Schrittwieser et al. 2020, arXiv 1911.08265):**
  - It learns the model, but the paper names the limits of planning. Abstract: "Tree-based planning
    methods have enjoyed huge success in challenging domains, such as chess and Go, where a perfect
    simulator is available."
  - Footnote: "Imperfect information games such as Poker are not directly addressed by our method."
  - Compute (Appendix): "For each board game, we used 16 TPUs for training and 1000 TPUs for selfplay."
  - Useful for us (§ Results): in Atari, gains from planning "plateaued at around 100 simulations. Even
    with a single simulation – i.e. when selecting moves solely according to the policy network – MuZero
    performed well". In other words, the trained policy absorbs much of what search adds.
- **Leela Chess Zero (T1, lczero.org technical explanation):**
  - An open reproduction of AlphaZero's PUCT search plus self-play: "Leela uses its neural network
    trained without human knowledge for both value and policy generation."
  - Its training loss predicts the outcomes and search policies of self-play games ("The NN improves in
    a feedback loop by trying to predict who wins each self-play game").
- **Correction to a common belief about Stockfish NNUE (T1):** NNUE is **not** a self-play RL network
  trained on a win reward. It is a supervised regression onto search evaluations, partly Leela's.
  - Stockfish 12 announcement: "The network is optimized and trained on the evaluations of millions of
    positions at moderate search depth."
  - Stockfish 14 announcement: "a collection of billions of positions evaluated by Leela that we have
    combined with billions of positions evaluated by Stockfish to train the NNUE net".
  - The nnue-pytorch wiki: the Stockfish data generator "works by doing self-play games and collecting
    positions and their evaluations along the way", with "depth 9 still seems to be the sweet spot".
  - The same wiki on Lc0 data: "Datasets produced in this way are of higher quality than the ones
    generated with Stockfish, and generally end up producing better networks."
  - The loss blends the search score with the game result
    (`wdl_value_target = lambda_ * wdl_eval_target + (1 - lambda_) * game_result`).
  - Lesson: the strongest chess engine distils a search into a fast net. It does not learn from wins
    alone.

### 2. Real-time and imperfect-information games

**AlphaStar (StarCraft II).** Only the Nature abstract and Extended Data captions could be fetched; the
main text is paywalled. The claims below come from those pages and DeepMind's two blog posts (T1).

- Supervised init:
  - "The neural network was initially trained by supervised learning from anonymised human games
    released by Blizzard." (blog, Jan 2019)
  - "The League training is fully automated, and starts only with agents trained by supervised
    learning" (blog, Oct 2019).
- From scratch: "there would be almost no chance of a system developing successful strategies in such a
  complex environment without some prior knowledge." (blog, Oct 2019, § exploration)
- Human data stays in the loop during RL: "AlphaStar then used a form of distillation throughout
  self-play to bias exploration towards human strategies." The IL policy "played the game better than
  84% of active players."
- Why plain self-play fails:
  - "Forgetting can create a cycle of an agent 'chasing its tail', and never converging or making real
    progress."
  - "even fictitious self-play techniques were insufficient to produce strong agents".
- The league: "we need both main agents whose goal is to win versus everyone, and also exploiter agents
  that focus on helping the main agent grow stronger by exposing its flaws".
- PFSP beats FSP (Extended Data Fig. 5 caption): "PFSP-based training outperforms FSP under all measures
  considered: it has a stronger population ... provides a less exploitable solution".
- Non-transitivity is real (Extended Data Fig. 8 caption): "around 3,000,000 rock–paper–scissor cycles
  ... that involve at least one exploiter, and around 200 that involve only main agents."
- Compute: "The AlphaStar league was run for 14 days, using 16 TPUs for each agent ... up to 200 years
  of real-time StarCraft play." (blog, Jan 2019)

**OpenAI Five (Dota 2) (T1, Berner et al. 2019, arXiv 1912.06680).**

- Pure self-play with no human data: "OpenAI Five is trained without any human gameplay data through a
  self-improvement process named self-play." (App. N)
- Opponent mix and its reason (App. N):
  - "80% of the games are played against the latest set of parameters, and 20% play against past
    versions".
  - The reason is "to obtain more robust strategies and avoid strategy collapse in which the agent forgets
    how to play against a wide variety of opponents".
- Compute (§ 4):
  - "ten months of training using 770±50 PFlops/s·days of compute".
  - Rerun from scratch after the project: "Rerun took 2 months and 150 ± 5 PFlops/s·days of compute" (§
    4.2).
- Surgery let training continue across environment changes. "we performed over twenty surgeries"; a
  restart after each would have cost far more.
- Not a pure win reward (§ 3.2): "we maximize a reward function which includes additional signals such
  as characters dying, collecting resources, etc."
- Restricted game: "Subset of 17 heroes — in the normal game players select before the game one from a
  pool of 117 heroes".
- Robustness against people (§ 4.1): out of 7,257 public Arena games, "Twenty-nine teams managed to
  defeat OpenAI Five for a total of 42 games". The 99.4% win rate counts "abandoned games (3140 of the
  7215 wins)" as wins.

**DeepNash (Stratego) (T1, Perolat et al. 2022, arXiv 2206.15378).** It works from scratch without search,
using game-theoretic regularisation (R-NaD).

- Method (abstract): "a game-theoretic, model-free deep reinforcement learning method, without search".
- Naive self-play is unstable: "it has been empirically challenging to stabilize such learning algorithms
  when scaling up to complex games, as for example Capture the flag, Dota and StarCraft".
- The usual fixes are "training against past versions of the agent ... or by adding reward-shaping ...
  or expert data", which "lack theoretical foundations, remain hard to tune".
- Results: "a win rate of over 97%" against existing bots, and "a win rate of 84%" against humans on
  Gravon, where it ranked in the top 3.
- Why no search: "searching for a Nash equilibrium in imperfect information games requires estimating
  private information ... Stratego computationally challenges all existing search techniques".

**Poker and general search** (Pluribus, ReBeL, Student of Games):

- **Pluribus (T1 blog, Meta AI):**
  - Self-play blueprint plus shallow search: "The AI starts from scratch by playing randomly".
  - Compute: "We trained the blueprint strategy for Pluribus in eight days on a 64-core server ... No
    GPUs were used."
  - It works because poker has few discrete actions and its information sets can be enumerated.
- **ReBeL (T1, arXiv 2007.13544):**
  - Conclusion: "the input to its value and policy functions currently grows linearly with the number of
    infostates in a public state. This is intractable in games such as Recon Chess".
- **Student of Games (T1, arXiv 2112.03178):**
  - It unifies search and self-play for perfect- and imperfect-information games, but has the same
    limit: "requires enumerating the information states per public state, which can be prohibitively
    expensive".
  - And: "substantial computational resources are used to attain strong play".

**Theory: fictitious self-play, PSRO and non-transitivity**

- **NFSP (T1, Heinrich & Silver, arXiv 1603.01121):** "NFSP approached a Nash equilibrium, whereas common
  reinforcement learning methods diverged." This is the reason to play against an *average* of past
  policies, not only the latest.
- **PSRO (T1, Lanctot et al. 2017, arXiv 1711.00832):** "policies learned using InRL can overfit to the
  other agents' policies during training, failing to sufficiently generalize during execution."
- **Balduzzi et al. 2019 (T1, arXiv 1901.08106):** "If the game is approximately transitive, then
  self-play generates sequences of agents of increasing strength. However, nontransitive games, such as
  rock-paper-scissors, can exhibit strategic cycles".
  - Clash Royale deck matchups are rock-paper-scissors by design.
  - Within one mirror, play may be closer to transitive. FirstLight Zero's main agents improved steadily;
    see below.

**Smaller-budget and Clash Royale precedents**

- **FirstLight Zero (T1, author's repo docs, Nov 2026; not peer reviewed; 47 stars when fetched).**
  This is the closest analogue: the same deck, PPO self-play from random weights.
  - Claim: "After 1,450 training rounds, the 1.17M-parameter model beats a 16.8M-parameter imitation model
    that was trained on 193,530 top ladder games." v1460 beat it 39 of 40 games.
  - Scheme: "Half the games are current against current, with both seats training. The other half are
    current against an older snapshot". Snapshots are chosen "by PFSP with weight (1 − p)², ... plus a 10%
    uniform share."
  - Why it plays old versions: "a policy that only meets its current self can forget how to beat what it
    used to do."
  - Reward is shaped, not win-only: "±1 for the result. A potential on tower hit points (β = 0.2)" plus
    elixir-overflow and King-activation penalties.
  - Cost: "Each round collects 1,024 episodes". "1,500 rounds took 43.3 hours". That is about 1.5 M games,
    roughly 35k games an hour. The hardware for the run is not stated; the code supports several GPUs and
    hosts.
  - Curve against the IL "Boss" (in the mirror, Boss on argmax):
    - 0% until v260;
    - 27% at v360–540;
    - first snapshot above 50% at v540;
    - 89% at v1110–1450.
  - Strategy collapse, seen and recovered from:
    - "every self-play game runs the full five minutes" once no version threw Fireball;
    - "Fireball comes back around v500 after two to three hundred versions away".
  - Limits, from the author: "This covers one deck. Change the deck and Zero can't play at all." And: "All
    of this is model against model. It doesn't tell you how Zero does against strong human players."
  - Caveat (my reading of FirstLight CR's README): its engine is a native one, extracted from a game-client
    build ("The supported engine is Null's Royale 15.535.13"). Its fidelity to the game may therefore
    differ from a reimplemented simulator like ours.
  - The same author's main pipeline is IL first, then PPO. FirstLight CR's training doc says of the
    shipped IL checkpoint: "The included `checkpoints/General/checkpoint-step-00000460.pt` is one starting
    point".
- **KataCR (T1, arXiv 2504.04783):** offline RL (decision transformer) from 105 expert episodes, on a
  real phone.
  - Best win rate against the built-in AI was 10% (Table 3).
  - "our agents still cannot consistently defeat the built-in AI, falling short of human-level
    performance."
  - Phone timing: "The average decision-making time is 120ms, and the perception fusion time is 240ms."
    That is relevant to any search budget.
- **RoyaleGym / RoyaleLearn (T1, repo docs, Sep–Nov 2026).** The site royalegym.github.io returned 404;
  the docs were read on GitHub and on the /RoyaleGym/ subpath.
  - The ladder doc's default mix is "50% mirror", "35% pool", "15% scripted". It weights the pool by
    PFSP, uses scripted anchors (noop, random_legal) and a Wilson gate, and offers rollback and stall
    rules.
  - It has `seat_decks` for "Training one deck against a field of others".
  - Honest status: "Nobody has trained a bot with this yet. All of the above is about how fast the loop
    turns, not about whether turning it produces a good player." So it has **no published self-play
    results**.
  - Throughput on a 4-core laptop with an RTX 3050: "the update was 71 to 83 percent of the whole thing
    ... training time is graphics card time, not battle engine time."
- **Gym-μRTS (T1, Huang et al. 2021, arXiv 2105.13807):**
  - The full-game RTS bot beat every past competition bot in "about 60 hours of training using a single
    machine (one GPU, three vCPU, 16GB RAM)".
  - It trained against scripted bots, not itself. Against CoacAI alone, "we frequently see the agents
    being defeated by AIs as simple as WorkerRush", so they mixed in 4 other bots.
  - Self-play was left for future work.
- **Honor of Kings MOBA (T1, Ye et al. 2020, arXiv 2011.12692):**
  - Curriculum: "start with training fixed lineups, i.e., 5 fixed heroes VS another 5 fixed heroes, via
    self-play RL. 2) Distillation."
  - Reason: "Presenting disordered agent combinations for training leads to degraded performance".
  - Compute: "320 GPUs and 35,000 CPUs" per experiment.
  - This is relevant to "one deck first, then the field".
- **Gran Turismo Sophy (T1, Nature 2022 abstract page):** model-free deep RL with "mixed-scenario
  training" and a shaped "sportsmanship" reward; "All data are generated from scratch by the agent".
  - Its "simulator" *is* the deployed game, so there is no sim-to-real gap. We have one.
- **Not researched (gap):** Lux AI and Hearthstone/LoR bots. I did not fetch them, so I make no claims
  about them.

### 3. From scratch vs imitation-initialised self-play

| Dimension | Evidence |
|---|---|
| Sample efficiency | AlphaStar: almost no chance from scratch in full SC2 (T1 blog). FirstLight Zero: from scratch, 0% against the IL model for the first ~260 rounds (~270k games) and parity only at ~v540 (~550k games), in the mirror (T1). An IL init starts at the IL model's level, so that early stretch is the minimum cost an IL init saves (my inference). |
| Final strength | FirstLight Zero: from-scratch self-play surpassed IL (97.5%) in its narrow mirror. OpenAI Five reached world-champion level from scratch with 770 PFlops/s-days on a restricted game. piKL (T1, arXiv 2112.07544): "regularizing search based on the KL divergence from an imitation-learned policy results in higher human prediction accuracy and stronger performance than imitation learning alone." |
| Human-likeness | piKL: self-play policies "may produce policies that are difficult for humans to understand"; KL to IL keeps them human-like. AlphaStar distilled toward human strategies throughout training. |
| Robustness to unfamiliar opponents | FirstLight Zero: cannot play other decks. OpenAI Five: lost 42 public games to 29 teams. Gym-μRTS: training against one opponent lost to trivial rushes. PSRO: independent RL overfits to its training partners. |
| Reward hacking / simulator exploits | DeepMind (T3 blog, "Specification gaming"): "Another class of specification gaming examples comes from the agent exploiting simulator bugs." RoyaleLearn design doc (T1): "a bot that exploits a simulator artefact would score well on parity and badly on the thing anyone cares about." FirstLight Zero found degenerate equilibria (5-minute stalls, no Fireball) and detected them through per-version card-use and game-length statistics, plus a fixed outside opponent. |

### 4. Search (MCTS or MuZero-style) for our setting

- **The simulator allows lookahead.** RoyaleSim docs (T1): "A battle saves to about 12 kB and loads back
  to the identical state hash. Four branches off one save". The engine ran at "20,219" ticks/s on a
  loaded laptop. A battle is 20 ticks per second of game time (3,600 ticks for 3 minutes).
- **The blockers for decision-time search are information, not speed:**
  - The opponent's hand, cycle and elixir are hidden. Sound search needs belief states, and
    ReBeL/Student of Games scale linearly with infostates (quotes above). DeepNash dropped search for
    this reason.
  - Moves are simultaneous and real-time, so the "next move" of the opponent is undefined.
  - In the real game the state comes from a noisy detector with about 170 ms latency. Hit points, attack
    timers and exact positions are not observable, so a branched simulator state would be a guess.
  - The simulator drifts from the game (about 57% crown agreement on re-simulated replays). Rollouts
    would optimise for the simulator.
- **Budget (*estimate*):** 0.5 s per decision, minus about 170 ms latency, minus perception (KataCR:
  240 ms fusion plus 120 ms decision on a laptop) leaves roughly 100–200 ms for compute.
  - A 10 s rollout is 200 ticks, about 10 ms engine-only per core, plus about 40 batched policy calls.
    So about 100 short determinised rollouts per decision on 12 cores is feasible in principle.
  - Whether they would help is unknown. MuZero's own finding is that the raw policy "performed well"
    with a single simulation once trained.
- **Verdict:** no decision-time search in version 1. Search is more promising at *training* time as a
  policy-improvement operator (expert iteration: search inside the simulator, distil into the policy),
  as NNUE does with search. Treat that as a later experiment, not a dependency.

### 5. Compute reality

Sourced numbers:

| Project | Games or compute | Hardware | Tier |
|---|---|---|---|
| AlphaZero chess | 44 M games, 9 h | 5,000 TPUv1 + 64 TPUv2 | T1 |
| MuZero board games | n/a | 1,000 TPUs self-play + 16 training | T1 |
| AlphaStar | 14 days, ≤200 years of play per agent | 16 TPUs per agent | T1 |
| OpenAI Five | 770 PFlops/s-days (Rerun 150) | up to 1,536 optimiser GPUs | T1 |
| Honor of Kings | per experiment | 320 GPUs + 35,000 CPUs | T1 |
| Pluribus blueprint | 8 days | 64-core CPU, no GPU | T1 |
| Gym-μRTS | 60 h | 1 GPU, 3 vCPU | T1 |
| FirstLight Zero (X-Bow mirror) | ~1.5 M games, 43.3 h; parity with IL at ~0.55 M | unstated | T1 (author) |
| RoyaleLearn | no trained bot; update-bound on a small GPU | 4-core laptop, RTX 3050 | T1 |

**Our box (*estimate*, unmeasured):**

- **Engine:** about 12k 5-minute battles an hour per core (6,000 ticks at about 20k ticks/s). On about 12
  free cores that is about 140k battles an hour, so the engine is not the bottleneck.
- **Decisions:** about 600 per seat per 5-minute match at 0.5 s, so 600–1,200 forward passes per battle.
- **Learner:** I assume a few-million-parameter transformer on a 3080 Ti processing about 10–30k PPO
  samples per second over about 3 epochs. That gives about **10–30k battles an hour end to end**, or
  250–700k a day. RoyaleLearn's measurement says to expect the update, not the engine, to bind.
- **From scratch, mirror only:** FirstLight Zero needed about 1.1–1.5 M games, which is **about 2–6 days**
  on our box.
- **From the IL init, against a multi-deck field:** the first useful gain should come in about 0.5–2 M
  games (1–8 days). Approaching a plateau against the whole field may take 3–10 times more. That last
  figure is a guess with no source behind it.
- **Measure first:** before committing, measure one iteration of our trainer at the chosen batch size,
  as RoyaleLearn's `bench` advises.

### 6. Evaluating self-play agents

- RoyaleLearn ladder doc (T1): self-play win rate is uninformative. "Half is what self-play always
  reports, at every skill level, including none." Its fixes are frozen snapshots plus scripted anchors
  "whose strength never changes", and a Wilson-interval gate.
- AlphaStar evaluated against humans on Battle.net (MMR), not its league. OpenAI Five used professional
  and public games. DeepNash used existing bots and Gravon humans. FirstLight Zero used a fixed IL model
  that never took part in training, on fixed seeds, plus a Bradley–Terry round robin with bootstrap
  intervals. Its evaluation protocol also checks determinism: "All 6,040 games against Boss were
  replayed in the engine from the recorded actions, and all of them matched."
- AlphaStar Extended Data Fig. 8 and Balduzzi: league ratings hide non-transitive cycles. A rising Elo
  inside the league does not show robustness.

## Recommendation for our setup

These are my proposals. Starting numbers are tunable defaults, not sourced values.

1. **Initialisation: the IL policy, with an adaptive KL penalty toward it.** This is the AlphaStar
   pattern: supervised init, then distillation toward human play throughout. piKL's result supports the
   KL anchor.
   - Start the KL target tight and loosen it on a schedule only while the external panel (item 6)
     improves.
   - Keep the KL term on the X-Bow seat, and a *stronger* one on any field-deck seat the learner plays,
     so opponents stay human-like.
2. **Optional control run: FirstLight-Zero-style from scratch**, X-Bow mirror only, a few days by the
   estimate above.
   - Its purpose is to discover non-human strategies and to measure how much the IL init saves. It is not
     the bot we ship.
   - Anything it finds that IL never does should be checked for being a simulator artefact (item 7)
     before anyone trusts it.
3. **League design** (per-battle opponent mix; the learner always plays X-Bow):

   | Share | Opponent | Who learns | Purpose |
   |---|---|---|---|
   | 30% | Live learner playing a field deck | both seats; the field seat has a stronger KL to IL | an improving opponent across decks (AlphaStar "main agent") |
   | 25% | Frozen IL policy on field decks, never evicted | X-Bow seat only | anchor to human play; the opponent we will actually meet |
   | 25% | Past snapshots, PFSP weight (1−p)² + 0.05 offset, on field decks and the mirror | X-Bow seat only | against forgetting and cycles (OpenAI Five 20%, FirstLight Zero 50%) |
   | 10% | Main-exploiter: from the IL init, trains only against the current main, reset at each gate | exploiter seat | exposes holes (AlphaStar) |
   | 10% | Scripted bots (push, defend, patient, random) | X-Bow seat only | robustness to odd or degenerate play (Gym-μRTS lesson) |

   - **Field decks:** sample from the deck frequencies in the 400k-battle corpus, with temperature, and
     upweight X-Bow's losing matchups. The HoK curriculum supports starting with a small set of
     archetypes (top 10–20) before the full tail.
   - **Reward:** ±1 for the win plus a small zero-sum tower-HP potential (FirstLight Zero used β = 0.2).
     Avoid card-specific shaping.
4. **Search:** none at decision time. Revisit only after real-game evaluation exists, and only as
   training-time policy improvement.
5. **Sim-to-real hardening during self-play:**
   - Inject our phone-loop conditions into the simulator observations and actions: detector-style noise,
     dropped units, about 170 ms action latency with jitter, and hidden-information masking that matches
     what the screen shows.
   - Randomise the RoyaleSim calibration constants that are still marked "guess" in its ledger (the engine
     accepts `calibration_overrides`), so the policy cannot rely on one exact value.
6. **Evaluation:** a fixed panel, run at every gate.
   - (a) The frozen IL policy on a **held-out** deck set that training never samples. Argmax and sampled.
   - (b) Scripted anchors.
   - (c) The previous champion.
   - (d) Later: FirstLight Zero's public checkpoints in the mirror. This needs an observation adapter; it
     has a different engine and specification. Not downloaded.
   - Use the same seeds, both seats, and Bradley–Terry with bootstrap intervals. About 400 games per
     comparison gives ±5 percentage points at 95%. FirstLight Zero's 40 games give about ±15 points.
   - Final ground truth is real games through the phone bridge. The operator decides the game mode.
7. **Stop and alarm rules:**
   - Stall: stop after 10 gates with no promotion, the RoyaleLearn default. Roll back to the champion
     after 2 gates in a row under 45% against it.
   - Divergence alarm: the league rating rises while the held-out panel falls. That signals overfitting
     to the league.
   - Collapse alarms:
     - a card's usage falls below 20% of the human rate for over 50 versions (FirstLight Zero's Fireball);
     - median game length moves toward 5 minutes or overtime (FirstLight Zero's stalls);
     - KL to IL passes a cap.
   - Simulator-exploit audit: each gate, list the X-Bow behaviours that win most and that the IL corpus
     never shows, such as placements or timings. Check them against RoyaleSim's accuracy ledger. Test the
     top few in the real game before trusting them.

## Risks

1. **Biggest: self-play optimises the simulator, not the game.** With about 57% crown agreement on
   re-simulated replays, any systematic simulator error is a reward the league will find and amplify.
   Specification gaming through simulator bugs is well documented. Mitigations: the KL anchor, calibration
   randomisation, the exploit audit, and real-game checks. None of them removes the risk; only real-game
   evaluation measures it.
2. **Narrow-field overfitting.** Training mostly in the mirror or against a few decks gives FirstLight
   Zero's "can't play other decks" failure. Real opponents play everything.
3. **Non-transitive cycling and forgetting** (AlphaStar, Balduzzi). League Elo can rise while real
   strength stalls.
4. **KL tuning.** Too tight and the bot is only the IL policy (about 57% simulator fidelity limits even
   that). Too loose and it drifts toward simulator artefacts.
5. **Compute on a shared box.** My throughput figures are estimates. If the learner is slower, a full
   league may take weeks. Measure one iteration first.
6. **Evaluation noise.** Small game counts (tens of games) cannot separate snapshots that differ by under
   15 points.
7. **Source caveats.** FirstLight Zero is one author's unreviewed docs, on a different engine, with an
   evaluation that is model against model. RoyaleLearn has no trained-bot results. The AlphaStar main text
   (Fig. 3 ablations) was not fetched; those claims rest on the blogs and figure captions.

## Sources

All fetched 2026-12-21 (curl, or `gh api` for GitHub).

1. Silver et al., "Mastering Chess and Shogi by Self-Play with a General RL Algorithm", arXiv 1712.01815 —
   https://arxiv.org/pdf/1712.01815 (T1)
2. Schrittwieser et al., "Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model", arXiv
   1911.08265 — https://arxiv.org/pdf/1911.08265 (T1)
3. Leela Chess Zero, "Technical Explanation of Leela Chess Zero" —
   https://lczero.org/dev/wiki/technical-explanation-of-leela-chess-zero/ (T1)
4. Stockfish, "Introducing NNUE evaluation" (2020) —
   https://stockfishchess.org/blog/2020/introducing-nnue-evaluation/ (T1)
5. Stockfish, "Stockfish 14" (2021) — https://stockfishchess.org/blog/2021/stockfish-14/ (T1)
6. nnue-pytorch wiki, "Training datasets" —
   https://github.com/official-stockfish/nnue-pytorch/wiki/Training-datasets (T1)
7. nnue-pytorch docs, nnue.md (loss with search score and game result) —
   https://raw.githubusercontent.com/official-stockfish/nnue-pytorch/master/docs/nnue.md (T1)
8. Vinyals et al., "Grandmaster level in StarCraft II using multi-agent RL", Nature 2019 (abstract and
   Extended Data captions only) — https://www.nature.com/articles/s41586-019-1724-z (T1)
9. DeepMind blog, "AlphaStar: Grandmaster level in StarCraft II using multi-agent RL" —
   https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/
   (T1)
10. DeepMind blog, "AlphaStar: Mastering the real-time strategy game StarCraft II" —
    https://deepmind.google/discover/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii/ (T1)
11. Berner et al., "Dota 2 with Large Scale Deep Reinforcement Learning", arXiv 1912.06680 —
    https://arxiv.org/pdf/1912.06680 (T1)
12. Perolat et al., "Mastering the Game of Stratego with Model-Free Multiagent RL", arXiv 2206.15378 —
    https://arxiv.org/pdf/2206.15378 (T1)
13. Meta AI blog, "Pluribus: first AI to beat pros in 6-player poker" —
    https://ai.meta.com/blog/pluribus-first-ai-to-beat-pros-in-6-player-poker/ (T1)
14. Brown et al., "Combining Deep RL and Search for Imperfect-Information Games" (ReBeL), arXiv 2007.13544
    — https://arxiv.org/pdf/2007.13544 (T1)
15. Schmid et al., "Student of Games", arXiv 2112.03178 — https://arxiv.org/pdf/2112.03178 (T1)
16. Heinrich & Silver, "Deep RL from Self-Play in Imperfect-Information Games" (NFSP), arXiv 1603.01121 —
    https://arxiv.org/pdf/1603.01121 (T1)
17. Lanctot et al., "A Unified Game-Theoretic Approach to Multiagent RL" (PSRO), arXiv 1711.00832 —
    https://arxiv.org/pdf/1711.00832 (T1)
18. Balduzzi et al., "Open-ended Learning in Symmetric Zero-sum Games", arXiv 1901.08106 —
    https://arxiv.org/pdf/1901.08106 (T1)
19. Jacob et al., "Modeling Strong and Human-Like Gameplay with KL-Regularized Search" (piKL), arXiv
    2112.07544 — https://arxiv.org/pdf/2112.07544 (T1)
20. Huang et al., "Gym-μRTS: Toward Affordable Full Game RTS Research with DRL", arXiv 2105.13807 —
    https://arxiv.org/pdf/2105.13807 (T1)
21. Ye et al., "Towards Playing Full MOBA Games with Deep RL", arXiv 2011.12692 —
    https://arxiv.org/pdf/2011.12692 (T1)
22. Wurman et al., "Outracing champion Gran Turismo drivers with deep RL", Nature 2022 (abstract page) —
    https://www.nature.com/articles/s41586-021-04357-7 (T1)
23. Wu et al., "Playing Non-Embedded Card-Based Games with RL" (KataCR), arXiv 2504.04783 —
    https://arxiv.org/pdf/2504.04783 (T1)
24. FirstLight Zero: README, docs/training_history.md, docs/architecture.md, docs/evaluation.md,
    docs/training_metrics.md, docs/getting_started.md — https://github.com/Jaasssoooonnnnn/FirstLight-Zero
    (T1, author's docs)
25. FirstLight CR: README and docs/training.md — https://github.com/Jaasssoooonnnnn/FirstLight_CR (T1)
26. RoyaleLearn: README, docs/ladder.md, docs/throughput.md, docs/design.md —
    https://github.com/royalegym/RoyaleLearn (T1)
27. RoyaleSim README and the engine page — https://github.com/royalegym/RoyaleSim and
    https://royalegym.github.io/RoyaleGym/repos/royalesim/engine/ (T1). The site root
    https://royalegym.github.io/ returned 404.
28. DeepMind blog, "Specification gaming: the flip side of AI ingenuity" —
    https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/ (T3)
