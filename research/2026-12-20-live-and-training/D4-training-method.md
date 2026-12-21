---
title: "D4: Training method for the Clash Royale X-Bow policy: imitation, RL fine-tuning, sim-to-real, evaluation, compute"
date: 2026-12-20
status: draft
---

## Question

How should we train a Clash Royale policy for one X-Bow control deck (tornado, tesla (evo), ice_wizard,
x_bow, rocket, knight (evo), the_log, skeletons), and possibly a deck-conditioned generalist? The plan
is behaviour cloning (BC) from about 156k re-simulated top-ladder replays, then PPO in RoyaleSim. The
policy must survive the real game through screen detectors, with about 170 ms of input latency and a
decision every 0.5 s. This file answers seven questions: imitation practice, specialist vs generalist,
RL fine-tuning, offline RL, sim-to-real, evaluation and compute. Each answer has evidence, a tier and a
"Do this" list.

Tiers: **T1** = official docs or papers by the authors of the system described. **T2a** = peer-reviewed
or arXiv measurement used as general evidence. **T3** = blog or opinion. Every quote below was copied
from a page I fetched on 2026-12-20. Numbers marked **[est]** are my own arithmetic, not measurements.

Two findings shape the whole file:

- **The Royale stack documents our exact stage-1 recipe.** The documented `royaleimitate.clone`
  defaults are "20 epochs, batches of 256, learning rate 3e-4, weight decay 0.01, patience 3" (T1,
  RoyaleImitate spec §19.12). These match our stage-1 settings, apart from the schedule (cosine plus
  early stopping there, OneCycle here).
- **FirstLight CR and FirstLight Zero are the closest prior work.** They trained Clash Royale IL then
  PPO, and FirstLight Zero trained a 3.0 X-Bow mirror. Their training histories are the most relevant
  evidence in this file. Both are T1 self-reports: model-vs-model results that nobody has reviewed.

## Answers

### 1. Imitation from game replays: filtering, wait/play imbalance, latency, augmentation, data size

**Findings**

*Filtering by skill.*
- AlphaStar Unplugged filtered StarCraft II ladder games by rating: "we only use games played by
  players with MMR greater than 3500, which corresponds to the top 22% of players". About 1.4M games
  were left (T2a, arXiv 2308.03526).
- Filtering harder hurt: "restricting the training set to fewer, higher quality episodes results in
  poorer performance". The best agent did both: "training using the full dataset followed by a
  fine-tuning phase on high quality data works best (BC-FT reference agent)" (T2a, same paper).
- The CS:GO BC agent used the same two stages: "We use a two-stage approach; initially training a deep
  neural network on this large noisy dataset, then fine-tuning it on smaller clean expert
  demonstrations" (T2a, arXiv 2104.04258).
- Our data is already top ladder (Ultimate/Royal Champion), so it is comparable to an MMR cut that has
  already been applied. More filtering would mostly shrink the data.

*Wait vs play imbalance.* This is the biggest known failure mode, and it has appeared in every comparable
project.
- **VPT (Minecraft):** "Early on in the project we found that the BC model would take a much larger
  fraction than 35% of null actions, often upwards of 95%." They removed null frames, and the best
  setting was "filtering only groups of 3 or more null actions" (T2a, arXiv 2206.11795).
- **KataCR (Clash Royale):** "only 4% of the total frames are action execution frames". Per-frame
  labels "would result in a severe long-tail problem, causing the model to rarely execute actions".
  They resampled action frames and replaced the binary target with a *delayed-action* target: time to
  the next action, capped. "We observed a 37% improvement in performance when transitioning from
  discrete prediction to continuous prediction" (T1/T2a, arXiv 2504.04783).
- **AlphaStar Unplugged** makes "wait" part of the action, so no no-op label is needed: "We augment
  each observation by adding the delay which contains the number of internal game steps until the
  next action" (T2a).
- **FirstLight CR (Clash Royale, 193k ladder games):** the IL policy was passive. General "still
  tended to wait on an empty arena under argmax". In evaluation, "original IL alone received one
  forced first action if it had not acted by 15 seconds" (T1, FirstLight_CR docs/training_history.md).
  FirstLight Zero's evaluation protocol forces both sides "to open after 15 seconds" (T1).
- **Focal loss** is the generic class-imbalance fix: it "down-weights the loss assigned to
  well-classified examples" (T2a, arXiv 1708.02002). No game-bot source I found uses it for no-ops.
  The game projects above all used subsampling or a time-to-act target instead.
- **[est] Our ratio.** 11M actions over 156k replays is about 70 plays per replay, or about 35 per
  seat (assuming the count covers both seats). At 0.5 s decisions, a 3 to 5 min match is 360 to 600
  rows per seat. Play rows are therefore about **6 to 10%** of all rows. That is less skewed than
  KataCR's per-frame 4%, but the same kind of problem.

*Action delay and latency in labels.*
- Pearce & Zhu found "inconsistent time lags between an action's application, its manifestation in
  the metadata, and observing the change on screen" (T2a).
- FirstLight's newer Everlight model "plays with the real game's timing: a card takes effect 20 ticks
  (1 second) after it is played" (T1, FirstLight_CR README).
- OpenAI Five bounded reaction time on purpose: "OpenAI Five can react to a game event in 217ms on
  average" (T2a, arXiv 1912.06680).
- KataCR reports a real-device loop of "120ms" decision plus "240ms" perception fusion (T1).
- What this means for us: a human's play at tick t reacts to the board some hundreds of ms earlier.
  Our deployed policy will see the board 170 ms or more late and act at a 0.5 s cadence. Training on
  perfectly fresh states with labels at the exact tick teaches a reaction speed the real loop cannot
  deliver.

*Augmentation.*
- KataCR used "Random card reshuffling: Shuffling all cards in the current input trajectory according
  to a random permutation", with the card labels remapped to match (T1).
- CS:GO used photometric augmentation only, "not ... spatial transformations, since this would
  invalidate mouse labels" (T2a).
- Our left-right mirror is label-preserving: the arena is symmetric and the cells mirror too. It is
  the right spatial augmentation.

*Model size and data size.*
- Tuyls et al. found BC loss and return follow power laws in compute. Return "follows an inverse power
  law plus constant with respect to the optimal cross-entropy loss, showing improvements in loss
  generally translate in better performing agents". Under partial observability it can "plateau well
  before expert performance in NetHack" (T2a, arXiv 2307.09423).
- AlphaStar Unplugged: halving width cut the win rate "from 83% to 76%", while halving depth "barely
  changes the win rate". Also, "no memory performs better than LSTM for behavior cloning" (T2a).
- FirstLight's IL "Boss" has 16.8M parameters and was trained on 193,530 games (T1).

*How many replays are enough.*
- KataCR used "105 episodes" and its agent "still cannot consistently defeat the built-in AI" (T1).
- In CS:GO, pretraining on the big dataset was worth about 10x the clean data: "around 20 hours of
  clean expert data would be needed to match the performance of the pre-trained model fine-tuned on
  just 2 hours" (T2a).
- AlphaStar Unplugged: a fraction of the 1.4M games came "close to the best", but "further reducing
  the dataset size significantly alters the performance" (T2a).

*Other Clash Royale projects.*
- ClashRoyaleBuildABot is a scripted framework. It "reads the game state from the screen and plays
  your deck using Python actions" (T1 README), so it offers no learning data or recipe.
- RoyaleImitate documents the replay route: rows are labelled "a card on a tile, or nothing". "A match
  is skipped when your catalogue lacks one of its cards, or when the engine refuses one of its plays".
  The split is by match, "because rows of one match are not independent" (T1).
- The public IL_Replay dataset card lists "252,238 replays and 17,836,160 actions" (T1, Hugging Face).
  Our 156k / 11M is presumably the reproducible subset or an earlier version; **unverified**.

**Do this**
- Keep the factorised heads: gate BCE on all rows; card and cell CE on play rows. Do **not** put a
  positive class weight on the gate. It would shift the gate's calibration in a way that is hard to
  undo.
- Instead, **subsample WAIT rows in the data loader**, VPT style:
  - Drop a fraction of rows inside long wait runs: keep every row within ±2 decisions of a play, and
    keep 1 in k of the rest, with k of about 4.
  - **Correct the gate prior when sampling** by adding log(1/k) to the gate logit. The policy then
    plays at the human rate.
  - Check this with one ablation: k=1 vs k=4 vs k=8, measured on calibration and on plays per minute
    in simulation.
- **Add a "time-to-next-play" auxiliary head**, KataCR/AlphaStar style. Use buckets of 0, 0.5, 1, 1.5,
  2, 3, 5 and 8 or more seconds, weight 0.25, on all rows. It turns sparse play events into a dense
  target, and it can replace the gate at run time if the gate turns out passive.
- **Latency-aware labels.** Pair each label with an observation taken d ticks earlier. Sample d
  uniformly from 3 to 10 ticks (150 to 500 ms) during training, and use the same d range in simulation
  RL (see Q5). Keep the action's target tick unchanged.
- **Augmentation.** Keep the mirror at p 0.5. Add a hand-slot permutation only if the 8 deck slots are
  not in a fixed per-deck order; the card head must stay permutation-consistent.
- **Data filtering.** No further skill filter on the all-deck stage. For the specialist, fine-tune on
  X-Bow-seat rows (see Q2). Log the per-match engine-refusal and skip counts, and drop a match whose
  rebuild diverges.
- **Size.** Start at about 5M parameters (d=256, 6 layers). Go to 15 to 20M only if validation NLL
  still falls on the all-deck data. Fit a small loss-vs-size curve (3 sizes) rather than guessing.

### 2. Specialist (one deck) vs generalist (all decks, deck-conditioned) with little specialist data

**Findings**
- **Pretrain broad, fine-tune narrow wins in every comparable source:**
  - AlphaStar Unplugged: "full dataset followed by a fine-tuning phase on high quality data works
    best" (T2a).
  - CS:GO: the 2 h fine-tune from pretraining matched an estimated 20 h trained from scratch (T2a).
  - Multi-Game Decision Transformer reports "rapid adaptation to new games via fine-tuning". "A
    single transformer-based model ... can play a suite of up to 46 Atari games" (T2a, arXiv
    2205.15241).
  - microRTS: "Fine-tuning and transfer learning were critical to making RAISocketAI competitive"
    (T2a, arXiv 2402.08112).
- **FirstLight CR, Clash Royale specifically (T1):**
  - The Hog 2.6 specialist could not be trained from the IL model directly: "Initial attempts from
    original IL struggled, so development moved to General initialization". General is an
    RL-improved all-deck model.
  - Real Hog replays were then added as demonstrations alongside PPO.
  - The specialist kept broad skill: "even excluding every candidate deck containing Hog Rider, it won
    59.45% against General".
  - The README: "General is a strong model across decks. The author used the Hog 2.6 specialist to
    reach Hall of Fame."
- **Counter-evidence for a mirror-only specialist (T1, FirstLight Zero):**
  - From random weights, with self-play only in a 3.0 X-Bow mirror: "After 1,450 training rounds, the
    1.17M-parameter model beats a 16.8M-parameter imitation model that was trained on 193,530 top
    ladder games" (39/40 games).
  - The limits it states itself: "This covers one deck. Change the deck and Zero can't play at all"
    and "All of this is model against model."
  - So a narrow RL specialist can beat a broad IL generalist *in its own matchup*. That says nothing
    about the ladder, where the opponent decks vary.

**Do this**
- **Stage 1a: deck-conditioned generalist BC on all decks.** Add 8 deck-card tokens (both sides' known
  cards) to the input. Train on both seats of every reproducible replay.
- **Stage 1b: X-Bow specialist fine-tune from 1a.**
  - Use rows where *our seat* plays our exact X-Bow list (or ≥6/8 of it) at lr 1e-4, with the
    all-deck data mixed in at about 20% to prevent forgetting (see Q3, Wołczyk).
  - Early-stop on held-out X-Bow replays. **Count the X-Bow battles first.** If there are fewer than
    about 1,000, rely on the mixture more heavily.
- Keep the generalist checkpoint. It is the KL anchor fallback and an evaluation opponent.

### 3. RL fine-tuning from a BC policy

**Findings**
- **Forgetting is the main failure mode, and a KL or BC anchor is the fix.**
  - VPT: "When training the early-game model without a KL loss to the original policy ... progress
    stalls after 100,000 episodes". In fine-tuning, "this KL divergence loss replaces the common
    entropy maximization loss" (T2a).
  - Wołczyk et al.: "vanilla fine-tuning rapidly forgets how to perform in parts of the state space
    not encountered immediately in the downstream task". Among the fixes, "BC is the most effective,
    followed by EM and EWC", while "In the context of NetHack, KS [kickstarting = KL to teacher] works
    best, followed by BC" (T2a, arXiv 2402.02868).
  - AlphaStar: "we employed imitation learning techniques (including distillation) to prevent
    AlphaStar from forgetting throughout training" (T1, DeepMind blog).
  - piKL: regularising toward the IL policy "produces policies that maintain high human prediction
    accuracy while being far stronger than the original learned policy" (T2a, arXiv 2112.07544).
  - RoyaleImitate ships exactly this: a reference-KL regulariser whose "budget (a constant 0.1)" sets
    an adaptive coefficient, plus `demo_bc`, "the BC cross-entropy on a batch of demonstration rows,
    added to the actor's loss each minibatch". The example uses coef 0.2 and 64 rows (T1).
- **The critic is not ready when RL starts.**
  - PIRLNav: "initialize the weights of the policy network with the IL-pretrained policy and
    initialize critic weights close to zero ... learn the critic weights on rollouts collected from
    the pretrained, frozen policy". Without that, "After the initial drop, the performance increases
    but the improvements on success are small" (T2a, arXiv 2301.07302).
  - RoyaleImitate's `warm_start` "can hold the actor still for the first iterations while the critic
    catches up" (T1).
- **Group / leave-one-out baselines vs GAE.**
  - RLOO's case rests on treating a whole LLM completion as *one* action: "it is more appropriate and
    efficient to model the entire generation as a single action". The other samples give "an unbiased
    estimate ... akin to a parameter-free value-function" (T2a, arXiv 2402.14740).
  - GRPO is "a variant of Proximal Policy Optimization (PPO)" built for memory savings (T2a, arXiv
    2402.03300).
  - A Clash Royale match is about 400 sequential decisions per seat under stochastic opponents, so
    that bandit assumption does not hold. With terminal-only ±1, every decision in a rollout gets the
    same advantage, and the variance grows with horizon.
  - Every successful game RL source I fetched uses a learned value with GAE: OpenAI Five, FirstLight
    Zero (γ/λ "0.9993 / 0.95"), and FirstLight CR, which added "tower-health shaping" to the terminal
    outcome (T1).
- **Fixed opponents get exploited.**
  - FirstLight CR trained against a frozen IL opponent only and reached 80.10%, but "296 of its 306
    wins came from matches where IL took at most three non-WAIT actions" (T1).
  - The fix was a mixture: 50% self-play, and in the other half frozen IL, Active IL and General.
    Opponent decks were drawn "30% focus / 40% weighted / 30% hard" (T1).
  - OpenAI Five: "80% of the games are played against the latest set of parameters, and 20% play
    against past versions" (T2a).
  - RoyaleLearn defaults to 50% mirror, 35% frozen pool and 15% scripted, because "A bot that only
    ever plays its most recent self forgets how to beat the things it already beat" (T1).
  - FirstLight Zero samples snapshots by PFSP "(1 − p)² ... plus a 10% uniform share" (T1).
- **Scale.**
  - FirstLight Zero (from scratch, mirror): "Each round collects 1,024 episodes". It first beat the
    IL Boss at v280 (~290k episodes), passed 50% at v540 (~550k), and reached 89% over v1110–v1450.
    "1,500 rounds took 43.3 hours". Its hardware is not stated on that page (T1).
  - FirstLight CR ran "1,528 concurrent matches, 40-game-second rollout segments, and eight GPUs"
    (T1).
  - microRTS: "RAI-BC trained for 23 GPU-days, and PPO fine-tuning RAI-BC-PPO took another 49
    GPU-days". PPO also regressed some matchups ("from 100% to 0%") (T2a).
  - LOCM: "ByteRL is easily exploitable ... by training an adversarial agent using behaviour cloning
    and subsequently fine-tuning it with ... reinforcement learning" (T2a, arXiv 2404.16689).

**Do this**
- **Make GAE plus value head the default**, not the group leave-one-out baseline.
  - Use γ 0.999, λ 0.95, and initialise the value head from the BC crown-difference head (it already
    estimates outcome).
  - Keep the group baseline only for **short branches** from saved mid-game states. RoyaleSim can
    "Save a battle, branch it". Use horizons of at most 20 to 40 s, scored by tower-HP change plus a
    value bootstrap at the cut.
- **Critic warm-up.** Hold the actor at lr 0 for the first 3 to 5 iterations (or until explained
  variance exceeds 0.3), then ramp the actor lr to 1e-5.
- **Anchors.** Keep the adaptive KL to the frozen BC policy (budget 0.1, clamp [0.03, 3]). Add a
  `demo_bc` replay loss on X-Bow human rows (coef 0.1 to 0.2, decayed to 0 after the first 30–50% of
  training). Drop the entropy bonus while KL is on.
- **Reward.** Terminal ±1 plus potential-based tower-HP shaping (FirstLight: β 0.2) and a small
  elixir-overflow penalty. The overflow penalty directly counters the passive BC failure.
- **Opponents.**
  - About 40% self-play mirror. About 40% frozen pool by PFSP: BC generalist, BC specialist, and
    snapshots every N updates.
  - About 20% field decks, played by the generalist BC with deck-conditioning: meta decks weighted by
    ladder frequency, plus a hard-matchup slice.
  - Exclude passive opponents, or force their opening, or the win rate becomes meaningless.
- **Budget.** Plan about 100k matches for the first gate. Expect 0.5 to 1.5M matches for large
  gains, using FirstLight Zero from-scratch as an upper reference.

### 4. Offline RL (CQL / IQL / Decision Transformer) vs BC then online simulation RL

**Findings**
- **AlphaStar Unplugged (the largest test).**
  - Offline RL did beat BC: "90% win rate against previously published AlphaStar behavior cloning
    agent".
  - But "the training of those offline Q-learning agents was very unstable, and they have 0% win
    rate". Return-conditioned BC and similar methods "all fail to outperform our unconditional
    behavior cloning baseline".
  - And offline RL stayed "far from the online RL performance of AlphaStar Final" (T2a).
- **KataCR (the only Clash Royale offline-RL work).** It used a Decision Transformer / StARformer on
  105 episodes and beat the built-in AI, but "still cannot consistently defeat" it. It adds that
  "creating offline reinforcement learning datasets requires substantial human effort" (T1).
- **When offline RL beats BC (Kumar et al.).** It does "under specific but common conditions such as
  sparse rewards or noisy data sources". Yet "a number of recent works have argued that BC performs
  better than offline RL on both expert and suboptimal demonstration data" (T2a, arXiv 2204.05618).
- **Every strong Clash Royale agent I found uses BC or random init, then online PPO in a simulator**
  (FirstLight CR, FirstLight Zero). None uses offline RL.

**Do this**
- Skip CQL, IQL and Decision Transformer. We have a deterministic simulator at about 16k battles/hour
  per core, so online RL is cheaper and better supported by evidence.
- One cheap offline step is allowed: a BC-FT pass on high-quality X-Bow rows (Q2). Optionally
  advantage-weight those rows with the BC value head, but only if it measurably helps the eval panel.

### 5. Sim-to-real: surviving detector noise and latency

**Findings**
- **Peng et al. (sim-to-real robotics).**
  - They randomised dynamics, latency ("The timestep between actions specifies the amount of time an
    action is applied before the policy is queried again") and "independent Gaussian noise applied to
    each state feature".
  - On the real robot: LSTM with randomisation 0.89 success; feedforward without randomisation 0.0.
    "The feedforward network trained without randomization is unable to perform the task under the
    real world dynamics" (T2a, arXiv 1710.06537).
  - Memory plus randomisation transferred best (0.89 vs 0.67 to 0.70 for feedforward variants).
- **The simulator itself is a gap.** RoyaleSim reports "56.5 % of non-tower unit-ticks land within
  250 native units, a quarter tile, of the recording" (T1, engine docs). An RL policy will exploit
  whatever the engine gets wrong.
- **FirstLight results rest on two simplifications.**
  - Zero evaluates with "No execution jitter" and "earliest legal delay, with a 200 ms ceiling" (T1).
  - The online FirstLight fork reads state from game memory ("a small C memory reader"; T1 README),
    not from vision.
  - So neither tests screen-detector noise. KataCR is the only Clash Royale vision-loop agent, and it
    never reached consistent wins against the built-in AI (T1).
- **The Royale stack enforces exact input parity.** RoyaleImitate shards make "a cloned actor see[s]
  bit-identical inputs to the ones PPO's rollout and update see" (T1). The same principle applies to
  sim vs real: the policy should be fed the detector's output format in training.

**Do this**
- **Build a detector-error model from D1's measured confusion and localisation errors,** and apply it
  to tokens during both BC and RL:
  - Token dropout p of about 0.05 to 0.15, with higher dropout for small or overlapping units.
  - Class confusion sampled from the measured confusion matrix.
  - x/y jitter with σ equal to the measured localisation error, about 0.25 to 0.5 tile.
  - HP-bar noise.
  - Elixir off by ±1 with small probability.
  - Hand-card misread with small probability.
- **Latency.** Execute each RL action 3 to 5 ticks after the decision (170 ms plus jitter), with a
  random decision phase. The same d range applies to BC observation lag (Q1).
- **Use memory.** Keep "my last 3 plays", and add a short state history: the previous 2 decision
  frames as tokens with an age feature, or a GRU over decisions. This follows Peng's LSTM result and
  helps the policy reconstruct state the detector drops.
- **Parity test before any real match.**
  - Record real matches through the detector pipeline.
  - Rebuild the same matches in RoyaleSim from the logged plays.
  - Compare policy action distributions on detector states vs sim states: KL and top-1 card
    agreement. A large gap means the noise model is wrong, not the policy.
- Train RL with the noise on from the start. A clean-sim policy fine-tuned with noise later must
  relearn.

### 6. Evaluation

**Findings**
- **Offline loss is a usable proxy, but only up to a point.**
  - BC loss and return are "highly correlated" across scales (T2a, Tuyls).
  - Win rates against weak or passive opponents mislead: FirstLight CR's 296 of 306 wins were against
    a near-silent opponent. "A higher win rate can accompany a more passive policy, and a more active
    policy can lose tactical quality" (T1).
- **Protocol (FirstLight Zero).**
  - Fixed seeds ("40 games ... on the same 40 seeds").
  - Round robin: "Elo comes from Bradley–Terry with bootstrap intervals".
  - A temperature sweep: "Sampling at 0.5 beats both the training temperature and pure argmax".
  - Their own warning on resolution: "50 versions is too close to tell apart with 20 games per pair"
    (T1).
- **Statistics.** Agarwal et al.: "we advocate for reporting interval estimates of aggregate
  performance and propose performance profiles" (T2a, arXiv 2108.13264).
- **AlphaStar Unplugged** used three metrics: Elo, win rate against a fixed bot, and "Robustness ...
  one minus the minimum win rate over the set of reference agents" (T2a).
- **[est] Sample sizes for a win rate near 50%:**
  - The 95% CI half-width is 1.96·√(0.25/n): about ±9.8 pp at n=100, ±4.9 pp at n=400, ±3.1 pp at
    n=1,000.
  - To detect 55% vs 50% (about +35 Elo) at α 0.05 with 80% power, n ≈ (1.96+0.84)²·0.25/0.05² ≈
    **785 games**. For 60% vs 50% (+70 Elo), n ≈ 200.
  - Paired seeds with seat swap cut the variance further.

**Do this**
- **Offline metrics per checkpoint**, on held-out replays split by match (and separately on X-Bow
  rows):
  - Gate: AUC, Brier and calibration error (ECE).
  - Card: top-1 and top-2 on play rows.
  - Cell: exact top-1, top-5, and **within-1-tile accuracy**. Half-tile cells make exact match harsh.
  - Time-to-play: MAE.
  - Value head: calibration.
  - **Behaviour statistics in simulation** against the human X-Bow distribution: plays per minute,
    first-play time, elixir leaked per match, and X-Bow, rocket and tornado usage per match.
- **Simulation gate, every K updates.**
  - 200 seeds × 2 seats = 400 paired games against each of a fixed panel: BC generalist, BC
    specialist, previous champion, and 3 to 5 field-deck BC opponents.
  - Report win rate with a Wilson CI, Bradley–Terry Elo with bootstrap, and robustness (the minimum
    win rate over the panel).
  - Promote when the lower CI bound against the champion is above 50%, with no panel member below
    45%.
- **Temperature sweep** at {0, 0.3, 0.5, 0.7} for the final pick.
- **Real game.** Only after the parity test passes. Use the mode the operator picks, at least 100
  matches per candidate (±10 pp). Log every match so it can be replayed in the simulator.

### 7. Compute

**Findings**
- **RoyaleSim speed (T1, engine docs).** "One worker did about 16,100 three-minute battles an hour
  and six did about 65,200", measured on a 4-core laptop. "Six worker processes get you about four
  times what one does". The docs also say "Nobody has trained a bot with this yet, so that is
  arithmetic on the battle rate rather than experience of a real run."
- **RoyaleLearn: the GPU update dominates (T1, throughput docs).** "An iteration took 30 to 35
  seconds. The update was 25 seconds of it and collection was 5 to 8 seconds" (2 workers × 24
  battles, 8,192 timesteps, RTX 3050 4 GB). "So on a small graphics card, training time is graphics
  card time, not battle engine time."
- **FirstLight Zero:** 1.5M episodes in 43.3 h, about 35k episodes/h, hardware unstated (T1).
- **OpenAI Five's cost split:** "GPUs running forward passes for the rollout workers (30%), as well
  as the actual rollouts CPUs running the selfplay games (30%)" (T2a).
- **[est] BC cost.**
  - Training FLOPs ≈ 6·N·T per row (N parameters, T tokens per row).
  - Small case, N=5M and T≈64: about 1.9 GFLOP/row. 10M rows × 20 epochs is about 3.8e17 FLOP. At an
    assumed 10 to 20 effective TFLOPS (bf16) on a 3080 Ti, that is **about 5 to 10 GPU-hours**.
  - Large case, N=20M and T≈96: about **30 to 60 GPU-hours**.
  - The X-Bow fine-tune (≤1–2M rows) takes **under 1 to 2 GPU-hours**.
  - The real bottleneck is likely data preparation. Re-simulating 156k replays is CPU work, so
    pre-build shards once.
- **[est] RL cost.**
  - The engine is not the limit (16k battles/h/core). Batched GPU policy inference and the PPO update
    are.
  - Scaling the RoyaleLearn 3050 figure (about 8k timesteps per 32 s, ≈ 0.9M decisions/h) by an
    assumed 4 to 6× for a 3080 Ti gives about 4 to 6M decisions/h. That is **about 5k to 10k
    matches/h** at about 400 to 800 trained rows per match. 100k matches would take about 10 to 20 h.
  - Our 2 epochs at lr 1e-5 is cheaper per row than RoyaleLearn's 3 epochs. The shared GPU and the
    WSL2 core count are the real unknowns.
  - Measure with `royalelearn bench`, or our own one-iteration benchmark, before planning.

**Do this**
- Run a one-iteration benchmark on the 3080 Ti and the WSL2 box. Record collection seconds, update
  seconds, decisions/s and GPU memory. Then size the workers: add CPU workers only while the update
  is not dominant.
- Pre-shard BC rows once: observations, masks, labels and match id, with a digest. Train from shards,
  not from live re-simulation.

## Recommended training recipe

**Data**
1. Rebuild all reproducible replays and log the skip and refusal counts. **Count the X-Bow-seat
   battles** (exact list, and ≥6/8 overlap).
2. Split by match: 90/5/5. Hold out a separate X-Bow validation slice of at least 5% of X-Bow matches.
3. Rows are both seats of every match, at a 0.5 s cadence. The observation is lagged by d ~ U{3..10}
   ticks relative to the label.
4. Sample WAIT rows as follows. Keep every row within ±2 decisions of a play; keep 1 in 4 of the rest.
   Correct the gate logit by log(1/4) at inference. Add a weight-1 ablation as a control.

**Stage 1a: generalist BC (deck-conditioned)**
- About 5M-parameter transformer with deck tokens added.
- Losses:
  - gate BCE 1.0
  - card CE 1.0
  - cell CE 1.0
  - next-card 0.5
  - value 0.5
  - **time-to-next-play 0.25 (new)**
- AdamW 3e-4, weight decay 0.01. Use a cosine or OneCycle schedule with **early stopping on
  validation NLL (patience 3)** rather than a fixed 20 epochs. Batch 256 to 1,024.
- Augmentation: mirror p 0.5; detector-noise model at half strength.

**Stage 1b: X-Bow specialist BC**
- Initialise from 1a. Use X-Bow-seat rows mixed 80/20 with all-deck rows, lr 1e-4, early stop on the
  X-Bow validation slice, detector noise at full strength.

**BC stop rule**
- X-Bow validation NLL plateaus.
- Gate ECE is below 0.03.
- In simulation self-play, plays per minute and first-play time fall within ±20% of the human X-Bow
  median, with no forced-opening fallback needed.

**Stage 2: RL in RoyaleSim**
- PPO clip 0.2, 2 epochs, minibatch 256, actor lr 1e-5.
- **GAE** with γ 0.999 and λ 0.95. The value head is initialised from BC; critic lr 1e-4.
- Critic warm-up: actor frozen for 3 to 5 iterations or until explained variance reaches 0.3.
- **Reward:** ±1 terminal, plus potential tower-HP shaping (β about 0.2), plus a small
  elixir-overflow penalty.
- **Anchors:**
  - Adaptive KL to the frozen 1b policy (target 0.10, clamp [0.03, 3]).
  - `demo_bc` on X-Bow human rows at 0.1 to 0.2, decayed to 0 by 50% of training.
  - No entropy bonus.
- **Opponents:**
  - 40% mirror self-play.
  - 40% PFSP pool: BC 1a, BC 1b, and snapshots every 4M environment steps, with weight (1−p)² plus a
    10% uniform share.
  - 20% field decks played by BC 1a, drawn 30% common / 40% frequency-weighted / 30% hard matchups.
  - Force the opening of any opponent that has not played by 15 s.
- **Domain randomisation, always on:** detector-noise model, 3 to 5 tick action delay, random decision
  phase.
- Group leave-one-out only for optional short branches (≤40 s) off saved states, with a value
  bootstrap at the cut.

**Evaluation and gating**
- Every about 50k matches: 400 paired-seed games against the panel.
- Promote when the Wilson lower bound against the champion is above 50% and the minimum over the
  panel is at least 45%.
- **Roll back** after 2 consecutive gates below 45% against the champion. This is RoyaleLearn's
  `rollback_below` idea.
- Alarms: reference KL above 1 nat, plays per minute drifting more than 30% from human, elixir leak
  rising.

**RL stop rule**
- 5 gates with no promotion, or the budget is spent.
- Then pick the final policy by Bradley–Terry round robin over the top 5 snapshots × temperatures {0,
  0.3, 0.5}.

**Compute budget [est]**
- Shard build: CPU, hours.
- BC 1a: about 5 to 10 GPU-hours (5M parameters, 10M rows) up to about 60 (20M).
- BC 1b: about 1 to 2 GPU-hours.
- RL: first milestone at 100k matches, about 10 to 20 h on the 3080 Ti. Full run 0.5 to 1M matches,
  about 2 to 8 days.
- Then the parity test, then at least 100 real matches per candidate.

## Open questions
- **X-Bow sample size.** How many reproducible battles have our exact list, and how many have ≥6/8
  of it? This decides how much stage 1b leans on the mixture.
- **Our dataset vs IL_Replay.** Is our 156k/11M a subset of IL_Replay (252k/17.8M)? Does "11M
  actions" count both seats? This changes the play-row fraction estimate.
- **Player metadata.** Do the replays carry per-player trophies or ratings? If yes, AlphaStar-style
  rating conditioning (set to max at inference) becomes possible.
- **Engine accuracy for our cards.** How accurate is RoyaleSim on X-Bow-specific interactions: X-Bow
  lock and range, tornado pull with the King Tower, the evo-tesla pulse, rocket on a tower? The 56.5%
  figure is an average over all units.
- **Detector error statistics (D1).** Per-class recall, localisation σ, and hand and elixir read
  error on the Mi 9 SE. The noise model in Q5 needs these numbers.
- **Decision cadence.** Is 0.5 s enough? FirstLight Zero decides "every 250 ms". A 0.25 s cadence
  doubles RL cost and widens the wait imbalance.
- **Throughput.** Real decisions/s on the shared 3080 Ti, and the WSL2 core count, measured by
  benchmark rather than estimated.
- **Transfer to human play.** None of the FirstLight results measure play against strong humans,
  apart from the author's Hall of Fame report (T1, anecdotal).

## Sources
All fetched 2026-12-20.
- T1 · RoyaleSim engine docs: https://royalegym.github.io/RoyaleGym/repos/royalesim/engine/ (also the PyPI page https://pypi.org/project/royalesim/)
- T1 · RoyaleImitate guide: https://royalegym.github.io/RoyaleGym/repos/royaleimitate/guide/
- T1 · RoyaleImitate spec (§19.6–19.12): https://royalegym.github.io/RoyaleGym/repos/royaleimitate/spec/
- T1 · RoyaleLearn throughput: https://royalegym.github.io/RoyaleGym/repos/royalelearn/throughput/
- T1 · RoyaleLearn ladder: https://royalegym.github.io/RoyaleGym/repos/royalelearn/ladder/
- T1 · IL_Replay dataset card: https://huggingface.co/datasets/VanguardX101/IL_Replay
- T1 · FirstLight CR README: https://github.com/Jaasssoooonnnnn/FirstLight_CR
- T1 · FirstLight CR training history: https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/training_history.md
- T1 · FirstLight CR training guide: https://github.com/Jaasssoooonnnnn/FirstLight_CR/blob/main/docs/training.md
- T1 · FirstLight Zero README: https://github.com/Jaasssoooonnnnn/FirstLight-Zero
- T1 · FirstLight Zero training history: https://github.com/Jaasssoooonnnnn/FirstLight-Zero/blob/main/docs/training_history.md
- T1 · OPFirstlight_CR README (memory-reader online fork): https://github.com/SodiumHypo/OPFirstlight_CR
- T1 · ClashRoyaleBuildABot README: https://github.com/Pbatch/ClashRoyaleBuildABot
- T1/T2a · Wu et al. 2025, KataCR, "Playing Non-Embedded Card-Based Games with Reinforcement Learning": https://arxiv.org/html/2504.04783v1
- T1 · DeepMind, "AlphaStar: Grandmaster level in StarCraft II using multi-agent RL" (blog): https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/ (the Nature paper page was fetched, but its body is paywalled; nothing cited from it)
- T2a · Mathieu et al. 2023, AlphaStar Unplugged: https://arxiv.org/abs/2308.03526
- T2a · Berner et al. 2019, Dota 2 with Large Scale Deep RL (OpenAI Five): https://arxiv.org/abs/1912.06680
- T2a · Baker et al. 2022, Video PreTraining (VPT): https://arxiv.org/abs/2206.11795
- T2a · Pearce & Zhu 2021, Counter-Strike Deathmatch with Large-Scale Behavioural Cloning: https://arxiv.org/abs/2104.04258
- T2a · Tuyls et al. 2023, Scaling Laws for Imitation Learning in Single-Agent Games: https://arxiv.org/abs/2307.09423
- T2a · Lee et al. 2022, Multi-Game Decision Transformers: https://arxiv.org/abs/2205.15241
- T2a · Wołczyk et al. 2024, Fine-tuning RL Models is Secretly a Forgetting Mitigation Problem: https://arxiv.org/abs/2402.02868
- T2a · Ramrakhya et al. 2023, PIRLNav: https://arxiv.org/abs/2301.07302
- T2a · Jacob et al. 2022, Modeling Strong and Human-Like Gameplay with KL-Regularized Search: https://arxiv.org/abs/2112.07544
- T2a · Ahmadian et al. 2024, Back to Basics (RLOO): https://arxiv.org/abs/2402.14740
- T2a · Shao et al. 2024, DeepSeekMath (GRPO): https://arxiv.org/abs/2402.03300
- T2a · Kumar et al. 2022, When Should We Prefer Offline RL Over Behavioral Cloning?: https://arxiv.org/abs/2204.05618
- T2a · Peng et al. 2018, Sim-to-Real Transfer of Robotic Control with Dynamics Randomization: https://arxiv.org/abs/1710.06537
- T2a · Agarwal et al. 2021, Deep RL at the Edge of the Statistical Precipice: https://arxiv.org/abs/2108.13264
- T2a · Lin et al. 2017, Focal Loss: https://arxiv.org/abs/1708.02002
- T2a · Goodfriend 2024, A Competition Winning Deep RL Agent in microRTS: https://arxiv.org/abs/2402.08112
- T2a · Haluška & Schmid 2024, Learning to Beat ByteRL (LOCM/Hearthstone): https://arxiv.org/abs/2404.16689

Not covered: no primary Lux AI or Kaggle writeup was fetched. The search only surfaced the microRTS
paper's claim that rules-based agents won Lux S2, and I did not fetch the Kaggle pages, so nothing is
cited from them.
