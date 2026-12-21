---
title: "D4 verification: primary-source check of the training-method claims"
date: 2026-12-21
status: draft
---

Scope: I checked the claims that D4-training-method.md rests on against the primary sources. I fetched
each source myself on 2026-12-21: arXiv HTML full text, raw GitHub docs and the RoyaleGym site. Every
quote below was copied from the fetched text. I did not take any quote from D4. "Section" means the
paper's own section or table numbering.

## Verdict table

| # | Claim | Verdict | Your quote (≤30 words) | Source + section |
|---|---|---|---|---|
| 1 | AlphaStar Unplugged: BC on all data then fine-tuning on a high-quality subset beats the subset alone; offline RL / Q-learning unstable or no better than BC | **PARTLY** | "However, the training of those offline Q-learning agents was very unstable, and they have 0% win rate against the very_hard bot." | arXiv 2308.03526, §5.5 Table 2 (BC-FT), §5.12 "Deep offline Q-Learning" |
| 2 | Pearce & Zhu: pretraining on big noisy data then fine-tuning on expert data helped; stricter filtering hurt | **PARTLY** (first half yes; second half is the **opposite** of the paper) | "Notably, training on the full dataset was worse than when training only on those sequences using AK47 (28% of online dataset)" | arXiv 2104.04258, §5 (hyperparameter paragraph), Appendix B Table 6; Fig. 9 |
| 3 | Tuyls et al.: how model and data size should scale together | **CONFIRMED** (D4's quotes are accurate; D4 did not extract the rule; extracted below) | "the model size for the loss prediction @40B, the return prediction @40B, and the return prediction @55B should be 138M, 32M, and 45M, respectively." | arXiv 2307.09423, §4.1 Table 1, §5 |
| 4 | KataCR: +37% from a delay target; the agent beat the built-in AI | **PARTLY** | "We observed a 37% improvement in performance when transitioning from discrete prediction to continuous prediction." / "our agents still cannot consistently defeat the built-in AI" | arXiv 2504.04783, §5.3 Table 3; §6 Conclusion |
| 5 | FirstLight Zero 39/40 vs the 16.8M IL model; FirstLight CR 296/306 wins vs a near-silent IL | **CONFIRMED** (with a selection caveat on 39/40) | "v1460 wins 97.5% against Boss, 39 of 40" / "296 of its 306 wins came from matches where IL took at most three non-WAIT actions." | FirstLight-Zero docs/training_history.md "v1100–v1450"; FirstLight_CR docs/training_history.md §2 |
| 6 | RoyaleSim fidelity: 56.5% vs 98.8% of unit-ticks within a quarter tile | **PARTLY**: D4 cites the **stale** 56.5%. Current is 98.8%. Both are in-sample. | "Without them, a unit is within a quarter of a tile of where it really was 98.8% of the time, measured on royalesim 0.1.10" | royalegym.github.io/RoyaleGym/accuracy/ "The headline"; /pieces/engine/; /repos/royalesim/engine/ "How accurate is it?" |
| 7 | Wołczyk et al. and VPT: a BC/KL term during RL fine-tuning prevents forgetting | **CONFIRMED** (caveat: Wołczyk's "BC" is distillation, not human labels) | "When training the early-game model without a KL loss to the original policy (No KL-loss) progress stalls after 100,000 episodes" | VPT arXiv 2206.11795 §4.4 + Appendix G (Table 6); Wołczyk arXiv 2402.02868 §3–4 |
| 8 | PIRLNav: critic warm-up with the actor frozen before RL fine-tuning from BC | **CONFIRMED** (but at a far larger scale than D4's "3–5 iterations") | "In the first phase, we rollout trajectories using the frozen policy, pre-trained using BC, and use them to learn a critic." | arXiv 2301.07302, §4 "Phase 1: Critic Learning", Table 2 |
| 9 | How cited sources handled no-op / wait imbalance | **CONFIRMED**: 4 of 4 handled it. None used loss weighting. | VPT: "filtering only groups of 3 or more null actions performed best" | VPT App. E.2; Pearce & Zhu §5; KataCR §4.3; AlphaStar Unplugged §3.1 |
| 10 | D4 compute: BC 5–60 GPU-h; RL 100k matches 10–20 h on a 3080 Ti; 16k battles/h/core | **NOT SUPPORTED** as a measurement. It is the author's arithmetic on a 3050 diagnostic figure. Only "16k battles/h" is sourced, and that is engine-only. | "No workstation or many_core run exists. Every number in those two profile columns is a choice, not a measurement." | RoyaleLearn throughput page, "The honest state of the figures" |

Tally: 5 CONFIRMED (3, 5, 7, 8, 9), 4 PARTLY (1, 2, 4, 6), 1 NOT SUPPORTED (10).

## Notes per claim

### 1. AlphaStar Unplugged (arXiv 2308.03526)
- **Confirmed (BC-FT).** Table 2 gives these win rates against very_hard:
  - BC on MMR>3500 (2,776,466 episodes): 84%.
  - BC on MMR>6000 only: 65%.
  - BC on MMR>6000, wins only: 51%.
  - BC on MMR>3500 then fine-tuned on MMR>6200 wins: 89%.
  - §5.5: "training using the full dataset followed by a fine-tuning phase on high quality data works best (BC-FT reference agent)".
- **Omitted by D4: the fine-tune set was winning games only.** Appendix A.3.2: "The data was restricted to episodes with $MMR>6200$ and reward $r=1$". That is 21,836 episodes, with lr 1e-5, cosine, for 1e9 frames.
  - So the paper's FT step filters on skill **and outcome**. D4's stage 1b filters by deck only.
  - Our lr 1e-4 is 10× the paper's.
- **Offline RL did beat BC.**
  - §5.11: "The three best agents utilize offline RL algorithms". These are MuZero Supervised (+MCTS), Offline Actor-Critic and Emphatic OAC. Against AlphaStar Supervised they score 90%, 93% and 90%.
  - All three start from the BC policy, and they improve only the function and delay arguments.
  - What failed:
    - DQN-style offline Q-learning was "very unstable" with 0% win rate.
    - CRR, BCQ, CWP and R-BVE gave no significant gain over BC (83–84% against very_hard).
    - RCBC "seemed to ignore the return conditioning".
    - AWR and PPO run offline were no better than BC / FT-BC.
  - The claim as worded ("offline RL / Q-learning variants were unstable or did not beat BC") is therefore half right. Q-learning and return-conditioning failed. BC-initialised actor-critic and MuZero beat BC.
  - D4's own text reports this correctly. Only the summarised claim overstates it.
- **Other checks.**
  - "far from the online RL performance of AlphaStar Final" is confirmed.
  - The width/depth figures (83%→76% at half width; 82% at half depth) are confirmed.
  - "no memory performs better than LSTM for behavior cloning" is confirmed. Caveat D4 omitted: "although the final values of the losses are higher". Transformers outperform no-memory at 2e10 frames.
  - "top 22%" is confirmed.

### 2. Pearce & Zhu 2021 (arXiv 2104.04258)
- **Confirmed.** The two-stage design: "initially training a deep neural network on this large noisy dataset, then fine-tuning it on smaller clean expert demonstrations".
  - Fig. 9 / §6 extrapolation: ~20 h of clean data from scratch matches 2 h fine-tuned from the pretrained model.
- **"Stricter filtering hurt" is the opposite of the finding.** §5: "training on the full dataset was worse than when training only on those sequences using AK47 (28% of online dataset) or AK47 & M4A1 ... (40%)".
  - Their reason: "different equipment requiring different play styles ... including this kind of data seems to degrade the ability of the agent with the AK47."
  - Table 6 (KPM, medium deathmatch):

    | Training data | Pretrained | After fine-tune |
    |---|---|---|
    | Full dataset | 1.61 ± 0.14 | 2.95 ± 0.10 |
    | AK47 only | 1.68 ± 0.10 | 3.14 ± 0.19 |
    | AK47 + undersampling + recurrent dropout | 2.23 | 3.72 |

  - Unfiltered KPM was 1.61 vs 1.68: within one standard error. The fine-tuned values (2.95 vs 3.14) overlap at 2 SE.
- **Relevance to Q2.** This is the closest published analogue of "filter by deck". A filter on play style (weapon) helped, or at worst did not hurt. It is weak evidence for giving deck-specific data more weight. It is not evidence for "do not filter".
- The "inconsistent time lags" quote D4 uses is about building the inverse-dynamics labels (§4.2.1). It is not about policy latency, so its use in D4's latency section is a stretch.

### 3. Tuyls et al. 2023 (arXiv 2307.09423)
- **What was measured.**
  - BC on 8 Atari games: Battle Zone, Q\*bert, Name This Game, Phoenix, Space Invaders, Bank Heist, Boxing, Breakout.
    - Each game uses about 1B samples of a single PPO expert.
    - CNNs of 1k–5M parameters.
  - BC on NetHack:
    - NLD-AA, extended to ~55B samples of the AutoAscend bot.
    - Transformers of 200k–200M parameters.
  - FLOP budgets ran from 1e14 to 5e18.
  - Metrics: held-out cross-entropy (~100 Atari / 10k NetHack trajectories), and mean return (100 Atari / ≥500 NetHack rollouts).
  - Demonstrators are single expert agents. There is no human data and the setting is single-agent (§2: "assumed to all come from the same expert").
- **Rule.** $N_{opt}=a_N C^{\alpha}$, $D_{opt}=a_D C^{\beta}$, $L_{opt}=a_L C^{\gamma}+b_L$, with FLOPs ≈ 6ND (NetHack only).

  Table 1 (NetHack; 95% CI in brackets):

  | Setting | Fit | α (model) | β (data) |
  |---|---|---|---|
  | BC loss | isoFLOP | 0.61 [0.52, 0.71] | 0.39 [0.29, 0.48] |
  | BC loss | parametric | 0.590 | 0.410 |
  | BC return | isoFLOP | 0.51 [0.43, 0.59] | 0.49 [0.41, 0.57] |
  | BC return | parametric | 0.605 | 0.395 |

  - For loss, model size should grow faster than data. For return, the isoFLOP fit says roughly equally.
  - Atari exponents appear only in figure legends (images), which I could not read.
- **Compute-optimal anchors stated (§5).** At D = 40B samples, N = 138M (loss) and 32M (return); at 55B, 45M (return).
  - That is about 290 samples per parameter for loss and ~1,250 for return.
  - The loss forecast matched "almost perfectly". The return models did slightly better than predicted.
- **D4's quotes are confirmed:**
  - "inverse power law plus constant"
  - "highly correlated"
  - "plateau well before expert performance in NetHack (but not in Atari)", with partial observability given as one candidate reason (§6–7).

### 4. KataCR, Wu et al. 2025 (arXiv 2504.04783)
- **Confirmed:**
  - The 4.01% action frames (113,981 frames, 105 episodes against a built-in AI rated 8000, both decks fixed).
  - The delay target $a^{delay}_i=\min\{j-i,T_{delay}\}$ with $T_{delay}=20$.
  - Random card reshuffling.
  - 120 ms decision plus 240 ms perception.
- **What the 37% is.** It is a relative change in Table 3's "Total Reward", the shaped reward of Eq. 2. The paper does not say which rows it compares.
  - StARformer-2L, L=50, discrete: −7.5. The best model (3L, L=50, continuous): −4.7. That is (7.5−4.7)/7.5 = 37%.
  - That pair also includes the 2L→3L change the paper credits separately with "+24%" (−6.2→−4.7).
  - The **same-architecture** comparison (2L, L=50: −7.5 vs −6.2) is about **17%**.
  - The striking effect is in action count: 21.9 actions per episode discrete vs 195.3 continuous. The discrete model barely acts.
- **Did it beat the built-in AI?** Barely.
  - Table 3 win rates over 20 games range from **0% to 10%**. The best is 2 of 20, and the discrete-action model wins 0%.
  - Conclusion: "our agents still cannot consistently defeat the built-in AI".
  - D4's "beat the built-in AI, but still cannot consistently defeat it" is technically true but overstates it.
- **Caveat D4 omitted.** KataCR used the delay as the **main** action target, replacing the per-frame binary, together with a resampling distribution (Eq. 8; action:non-action resampling ratio 24.92:1.04). D4 turns it into a 0.25-weight auxiliary head next to a gate, which KataCR did not test.

### 5. FirstLight Zero and FirstLight CR (GitHub docs)
- **Zero, confirmed.**
  - 1.17M parameters, from random weights, self-play only.
  - Boss = "IL Model Everlight": 16.8M parameters, trained on 193,530 human games, many decks.
  - "v1460 wins 97.5% against Boss, 39 of 40".
- **Caveats.**
  - **Selection.** Every 10th snapshot (~150 of them) played the same 40 seeds. 39/40 is the best single snapshot. The stable figures are 89% (v1110–v1450) and 91% (v1250–v1450 average).
  - **Protocol.**
    - Boss plays argmax. Zero samples at temperature 1.0 in this sweep.
    - Both sides use "earliest legal delay, with a 200 ms ceiling" and are forced to open after 15 s.
    - "No execution jitter".
    - Both sides play Zero's own mirror deck. Boss is a multi-deck model, possibly weak in this exact mirror; the docs do not say.
    - The Everlight README says that model was built for a 20-tick (1 s) deploy delay. Whether the Zero protocol matches Everlight's training timing is not stated.
  - **Different deck.** Zero's 3.0 X-Bow is X-Bow, Hero Knight, Evo Archers, Evo Tesla, Skeletons, Electro Spirit, Fireball and The Log. Ours shares only X-Bow, Evo Tesla, Skeletons and The Log, plus Knight vs Hero Knight. It is **not our list**, so FirstLight Zero is not a direct prior for our matchup.
  - Training details: γ/λ 0.9993/0.95, lr 3e-4, clip 0.2, 2 epochs, entropy 0.003, β 0.2 tower potential, overflow penalties 0.0225/0.075, and 50% current-vs-current with 50% against PFSP snapshots.
  - 1,500 rounds × 1,024 episodes took 43.3 h; hardware is not stated.
  - Limits, quoted: "Change the deck and Zero can't play at all"; "All of this is model against model."
- **CR, confirmed.**
  - §2: a learner trained "100% current–IL, with a frozen argmax IL opponent". Its "selected checkpoint reached 80.10%", and "296 of its 306 wins came from matches where IL took at most three non-WAIT actions."
  - Also: "original IL alone received one forced first action if it had not acted by 15 seconds" (evaluation only).
  - General "still tended to wait on an empty arena under argmax".
  - The Hog specialist excluding Hog decks won 59.45% against General.
  - D4 also omitted that Hog specialist 2 was **"more passive"** but stronger, and that the general-deck result fell 6.54 pp against IL.

### 6. RoyaleSim fidelity (royalegym.github.io)
- **56.5%**
  - Where: the older page /repos/royalesim/engine/.
  - What it measures: one run, engine 3258c87, build d872d792711934c2, 2026-09-22.
  - Population: 270,972 non-tower unit-ticks over a 73-recording corpus. 67 of the 73 play, "40 of those only as prefixes that stop at the first card the engine cannot load", and 6 do not play at all.
  - Hitpoints exact: 79.5% without towers.
- **98.8%**
  - Where: the current /accuracy/ and /pieces/engine/ pages.
  - What it measures: royalesim 0.1.10 (commit 8e6d7cc, build 04a8183e395b1e31), scored 2026-10-03.
  - Population: 73 recordings of 40 matches; 67 play, covering 37 matches, all scored start to finish. That is 602,830 non-tower unit-ticks.
  - Hitpoints exact: 99.3% without towers.
  - Per-card: Knight 97.9%, Goblins 99.5%, Skeletons 98.6%.
  - 51 of 67 recordings never diverge.
- **The page tells you not to compare them.** "Don't read the two as one jump ... Each figure belongs to its own run."
- **Both figures are in-sample.** "These are the recordings every change to the engine has been checked against for weeks. ... not how it does on battles it was never checked against. No figure for new battles is published yet."
- **Coverage gap that matters for us.** "76 basic cards and one hero ... no champions or evolutions, so those aren't measured here." Our deck has **Evo Tesla and Evo Knight**, which are unmeasured. The page's own advice: "treat what your bot learns about them as a guess until they are measured."
- **D4 is out of date.** D4 quotes 56.5% as current, and its open question ("the 56.5% figure is an average over all units") should be rewritten around 98.8%, in-sample, without evolutions.
- Side note: /accuracy/ says "Our own bots, built with RoyaleGym, play the real ladder: the account went from about 300 to 2,765 trophies in its first three days." The older engine and throughput pages still say "Nobody has trained a bot with this yet". The pages disagree by date. Neither is a controlled measurement.

### 7. Wołczyk et al. 2024 (arXiv 2402.02868) and VPT (arXiv 2206.11795)
- **Wołczyk, confirmed.** "Applying knowledge retention enhances the fine-tuning performance on all environments" (NetHack, Montezuma, RoboticSequence).
- **Caveats D4 omitted.**
  - **(a) The winner differs by environment.**
    - NetHack: "KS works best, followed by BC"; EWC "deteriorat[es] after some training".
    - RoboticSequence: "BC is the most effective, followed by EM and EWC".
    - Their advice: "when in doubt, it might be prudent to test both."
    - D4 quotes "BC is the most effective" without saying it is the robotics result.
  - **(b) Their "BC" is replay distillation.** It is $\mathbb{E}_{s\sim\mathcal{B}_{BC}}[D_{KL}(\pi_*(s)\|\pi_\theta(s))]$ on stored states, using the *pretrained policy's* outputs. It is not cross-entropy on human labels. Kickstarting is the same KL on the current policy's states.
    - So D4's adaptive KL to the frozen BC policy corresponds to KS. D4's `demo_bc` on human X-Bow rows is a third variant that neither paper tested.
  - The "rapidly forgets" phrase comes from the robotics Figure 2 caption: "the model rapidly forgets how to manipulate objects before learning to open the drawer".
- **VPT, confirmed.**
  - The KL to the frozen pretrained policy "replaces the common entropy maximization loss".
  - "progress stalls after 100,000 episodes" without it.
  - Table 6: ρ = 0.2 with per-iteration decay 0.9995.
  - Caveat: "a high coefficient ρ ... would prevent the agent from properly optimizing the reward function while a low coefficient ρ was ineffective".

### 8. PIRLNav (arXiv 2301.07302)
- **Confirmed.** Phase 1 trains only the critic, on rollouts sampled from the frozen BC policy, "until its loss plateaus. In our experiments, we found 8M steps to be sufficient". The critic's last layer is initialised "close to zero".
- **Phase 2.**
  - The actor LR is warmed from 0 to 1.5e-5, and the critic LR is decayed from 2.5e-4 to 1.5e-5, between steps 8M and 12M.
  - The CNN and the embeddings stay frozen.
  - Shared parameters use the lower of the two LRs.
- **Ablation (Table 2, HM3D val, 300M steps).**

  | Variant | Success |
  |---|---|
  | BC | 52.0 |
  | BC → RL, naive | 53.6 |
  | + critic learning | 56.7 |
  | + critic LR decay | 59.4 |
  | Full PIRLNav | 61.9 |

- **Mismatch with D4.** D4's "actor frozen 3–5 iterations or until explained variance 0.3" is far shorter.
  - In RoyaleLearn's laptop profile (32,832 transitions per iteration), 8M steps ≈ 240 iterations.
  - Nothing supports "3–5 iterations" or the 0.3 threshold.
  - PIRLNav gives a reason for **not** taking the critic from BC ("would be overly optimistic since all it sees are successes"). That reason does not apply to our data (wins and losses). Initialising the value head from BC's outcome head is therefore plausible but untested.

### 9. No-op / wait imbalance: what the sources did
- **AlphaStar Unplugged.** The delay is part of the action: "We augment each observation by adding the delay which contains the number of internal game steps until the next action" (§3.1).
- **VPT.** It dropped null frames.
  - "the BC model would take a much larger fraction than 35% of null actions, often upwards of 95%"
  - "filtering only groups of 3 or more null actions performed best" (App. E.2)
  - It applied **no prior correction** afterwards.
- **Pearce & Zhu.**
  - "undersampling with a probability of 0.2 or 0.4 was helpful", applied to non-scoring sequences.
  - "Periods of player immobility were filtered out in post-processing" (§4.2).
- **KataCR.** A delay target plus a resampling distribution (§4.3, Eq. 8).
- **None of the four used class-weighted loss or focal loss.**
- **Implication.** D4's "subsample WAIT k=4 then add log(1/k) to the gate logit" deliberately undoes the rebalancing at inference.
  - VPT's finding is that BC over-produced nulls well beyond the data rate (95% vs 35%). Restoring the prior may bring back exactly the passivity the subsampling fixes.
  - D4's planned k ablation should include "no correction" as an arm.

### 10. Compute numbers
- **What is sourced.**
  - **RoyaleSim:** "one worker did about 16,100 three-minute battles an hour and six did about 65,200", on a 4-core laptop with other jobs running, ±2× within an evening. This is the engine alone, with no policy inference in the loop. D4's "16k battles/h/core" is that figure.
  - **RoyaleLearn:**
    - Diagnostic shape: 2 workers × 24 battles, 8,192 timesteps, minibatch 256, RTX 3050 4 GB. It took 30–35 s per iteration, with 25 s of update.
    - The real laptop profile: 32,832 transitions per iteration, 3 PPO epochs, 64-channel 4-block network. "The two complete laptop profile iterations anyone has timed took 518 and 544 seconds", at minibatch 512, which spills memory.
    - "No workstation or many_core run exists."
- **Not sourced.**
  - BC 5–60 GPU-h comes from 6·N·T FLOPs with an assumed 10–20 effective TFLOPS.
  - The RL figure of 100k matches in 10–20 h uses the diagnostic 0.9M decisions/h, times an assumed 4–6× for a 3080 Ti.
  - Both are D4's own arithmetic and D4 marks them [est].
  - The 4–6× speed-up has no source.
  - From the laptop-profile timing (~32.8k transitions per ~530 s ≈ 0.22M/h), the same arithmetic gives about 4× fewer matches per hour than D4 started from.
- **Treat the RL budget as unknown until a benchmark runs on the 3080 Ti.** D4 itself says so in Q7's "Do this".

## Model sizing from the scaling-law paper

**What the law says if applied literally.**
- Using N_opt ∝ D^(α/β) from the 40B anchors:
  - 14M samples, one pass: N_opt ≈ **0.5k–8k parameters**.
  - 14M rows × 20 epochs = 280M processed samples: N_opt ≈ **60k–180k parameters**.
- Loss exponents (α/β ≈ 1.4–1.6) give the low end. Return exponents (≈1.04) give the high end.
- Equivalently, the anchors imply about 290 (loss) to 1,250 (return) processed samples per parameter at their scale.

**Why that cannot be used directly.**
1. **Out of range.** The smallest FLOP budget studied was 1e14. A 1M-parameter model on 14M samples is ~8e13, below the fitted range. The fits also drop the offset terms.
2. **Data-limited, not compute-limited.** The paper fits compute-optimal points with roughly fresh data (55B available, at most 40B used). We would repeat 14M rows for many epochs.
   - Repeated rows are worth less than fresh ones, so the "processed samples" figure overstates our data.
   - Our independent unit is the match (~156k), not the row. Rows within a match are strongly correlated.
3. **Different data.** The paper uses one expert bot per game in a single-agent setting. Ours is many humans in a two-player game, where the loss has more irreducible noise. The NetHack plateau result says return can stall before the loss does.
4. **Return vs loss.** The return-optimal model is 4× smaller than the loss-optimal one at the same data. Picking by validation NLL will tend to choose a larger model than the one that plays best.

**Practice in the same domain (all T1 self-reports).**
- FirstLight's Boss: 16.8M parameters on 193,530 games, so similar data to ours.
- FirstLight Zero: 1.17M parameters, RL only.
- RoyaleLearn's shipped laptop network: 64 channels, 4 blocks.

**Recommendation.**
- Treat sizing as a data-limited, overfitting question, and decide it by measurement.
- Shift D4's 3-point sweep **down**: about **0.5M, 1.5M and 5M** parameters, with the same epochs and early stopping on match-split validation NLL.
- Also score each size on short simulated play (plays per minute, a win rate against a fixed opponent), because NLL favours larger models than return does.
- Go above 5M only if 5M beats 1.5M on held-out NLL by more than the seed-to-seed spread **and** does not lose in simulation.
- The scaling paper supports none of D4's "start at 5M, go to 15–20M". If anything, it argues that at ~14M rows the compute-optimal model is far smaller. The only support for 5–17M is FirstLight's practice.
- **Limit of this recommendation:** no published scaling study covers multi-epoch BC on human data for a two-player game.

## Unsupported recipe items

Items in D4's "Recommended training recipe" that rest on no fetched source (the numbers are the author's choices):

**BC data and losses**
- WAIT subsampling details: the ±2-decision keep window, k=4, and the **log(1/k) gate-prior correction**.
  - VPT and KataCR support rebalancing.
  - No source corrects the prior back, and VPT's result argues against it (see note 9).
- Observation lag d ~ U{3..10} ticks for BC labels; the 3–5 tick RL action delay; the random decision phase. Unsourced. These are derived from our 170 ms measurement.
- The time-to-next-play **auxiliary** head (buckets, weight 0.25). KataCR made the delay the main target. The auxiliary form is untested anywhere.
- Loss weights (gate/card/cell 1.0, next-card 0.5, value 0.5). Batch 256–1,024.
- Detector-noise "half strength" in 1a and "full" in 1b.

**Stage 1b fine-tune**
- 80/20 X-Bow/all-deck mixture at lr 1e-4.
  - AlphaStar fine-tuned at lr **1e-5** on **winning**, high-MMR games only, with no mixture.
  - Wołczyk's retention is distillation during RL, not a supervised mixture.
- BC stop rule: gate ECE < 0.03; plays per minute within ±20% of the human median.

**RL**
- Actor lr 1e-5. Close to PIRLNav's 1.5e-5, which is fine. FirstLight Zero used 3e-4 from scratch.
- γ 0.999. Zero used 0.9993 at 250 ms decisions; at a 0.5 s cadence the same horizon is about 0.9986. Minor.
- **Critic warm-up "3–5 iterations or explained variance 0.3".** PIRLNav used ~8M steps until the critic loss plateaued, then a 4M-step actor-LR ramp.
- Value head initialised from the BC crown-difference head. Untested.
- KL "target 0.10, clamp [0.03, 3]" is from RoyaleImitate docs, which **I did not fetch**. VPT used a fixed ρ = 0.2 decaying by 0.9995 per iteration.
- `demo_bc` 0.1–0.2 decayed to 0 by 50%. FirstLight CR only says it "disabled imitation supervision, and continued PPO", with no schedule.
- "No entropy bonus" is supported by VPT (KL replaces entropy). FirstLight Zero kept entropy at 0.003, but it had no KL anchor.

**Opponents**
- The 40/40/20 opponent split. Zero used 50/50, and FirstLight CR General used 50% self-play.
- PFSP (1−p)² plus a 10% uniform share is confirmed from Zero. "Snapshots every 4M env steps" is unsourced.
- "30% common / 40% frequency-weighted / 30% hard" relabels FirstLight CR's "30% focus / 40% weighted / 30% hard".
  - That split was the **opponent-deck** draw in the Hog-specialist stage.
  - "focus" is not defined on the page I fetched, so "common" is an interpretation.
- Forcing the opening at 15 s is sourced, but as an **evaluation** rule in both FirstLight projects. FirstLight CR's Active IL run disabled the forced-opening fallback during training.

**Evaluation and budget**
- Evaluation gates: 400 paired games every ~50k matches; Wilson LB > 50%; panel minimum ≥ 45%; roll back after 2 gates below 45%; the KL > 1 nat alarm.
  - These are the author's thresholds. RoyaleLearn `rollback_below` is cited from a page I did not fetch.
- The whole compute budget (see note 10).

**Engine fidelity, which undercuts the recipe**
- Whether the engine is accurate for **our** deck is unsourced. The fidelity page excludes evolutions and champions. Our deck depends on Evo Tesla and Evo Knight, and on Tornado, Rocket and Ice Wizard, which have no per-card figure on the pages I read.

## Sources fetched

All fetched 2026-12-21: arXiv by curl of the HTML full text, GitHub by curl of raw markdown.

- arXiv 2308.03526 (AlphaStar Unplugged): https://arxiv.org/html/2308.03526
- arXiv 2104.04258 (Pearce & Zhu, CS:GO): https://arxiv.org/html/2104.04258
- arXiv 2307.09423 (Tuyls et al., IL scaling laws): https://arxiv.org/html/2307.09423
- arXiv 2504.04783 (KataCR, Wu et al.): https://arxiv.org/html/2504.04783
- arXiv 2402.02868 (Wołczyk et al.): https://arxiv.org/html/2402.02868
- arXiv 2206.11795 (VPT): https://arxiv.org/html/2206.11795
- arXiv 2301.07302 (PIRLNav): https://arxiv.org/html/2301.07302
- FirstLight Zero README: https://raw.githubusercontent.com/Jaasssoooonnnnn/FirstLight-Zero/main/README.md
- FirstLight Zero training history: https://raw.githubusercontent.com/Jaasssoooonnnnn/FirstLight-Zero/main/docs/training_history.md
- FirstLight CR README: https://raw.githubusercontent.com/Jaasssoooonnnnn/FirstLight_CR/main/README.md
- FirstLight CR training history: https://raw.githubusercontent.com/Jaasssoooonnnnn/FirstLight_CR/main/docs/training_history.md
- RoyaleGym accuracy page: https://royalegym.github.io/RoyaleGym/accuracy/
- RoyaleGym engine page: https://royalegym.github.io/RoyaleGym/pieces/engine/
- RoyaleSim engine docs (older figures): https://royalegym.github.io/RoyaleGym/repos/royalesim/engine/
- RoyaleLearn throughput: https://royalegym.github.io/RoyaleGym/repos/royalelearn/throughput/
- Also fetched, but nothing is cited from them: https://royalegym.github.io/RoyaleGym/resources/royalesim/ and https://royalegym.github.io/RoyaleGym/faq/
- One web search ("RoyaleGym RoyaleSim replay parity 98.8%"). It returned no relevant result, and the figure was found by fetching the site's /accuracy/ page.

Not fetched, so D4 items that rest on them are unverified here: RoyaleImitate guide and spec, RoyaleLearn ladder page, IL_Replay dataset card, OpenAI Five, Kumar et al., Peng et al., Agarwal et al., piKL, RLOO, GRPO, microRTS and LOCM.
