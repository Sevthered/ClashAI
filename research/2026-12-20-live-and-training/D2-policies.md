---
title: "D2: Public trained Clash Royale policies and screen-playing projects, and what we can reuse"
date: 2026-12-20
status: draft
---

## Question

Which Clash Royale playing agents with **released trained weights** exist in public, and which serious open projects play
the real game from the screen? For each one: what could a project reuse if it already has `royalesim` + `royalegym`, a
transformer policy (deck slot 0-7 + one of 36x64 half-tile cells + a wait gate), an X-Bow control deck (tornado, tesla,
ice_wizard, x_bow, rocket, knight, the_log, skeletons) and a Hog Earthquake deck?

**Short answer.** Yes, several trained policies have public weights (about 15 projects). **None is a drop-in.** Each one
has its own observation contract, card ids and placement grid (most use 32x18 = 576 tiles, not 36x64 half-tiles).
**No public policy plays our X-Bow deck.** The closest is FirstLight Zero (3.0 X-Bow mirror, 5 of our 8 cards), and it
runs on a different engine. The only weights trained on **our own stack** (`royalesim` + `royalegym`) are
`riccont/crai` (Hog 2.6) and RoyaleFish's 12.67M generation. Both are opponents or evaluation anchors, not teachers for
our decks. `vegetableleaf/ClashAI` publishes **no** weights anywhere I could find.

How it was checked: `gh api` (READMEs, release assets, git trees with file sizes), the HuggingFace API (model, space and
dataset search; per-file sizes), PyPI JSON, HEAD and range-0 requests on weight URLs (**nothing was downloaded**), the
RoyaleGym docs and TowerBench pages, and the arXiv abstract. Fetched 2026-12-20.

## Candidates table

"Fit for us" codes: **Opp** = usable as a fixed opponent or evaluation anchor; **Teach** = could be a teacher for
imitation or distillation after an adapter; **Idea** = reference only; **Perc** = perception, not policy.

| Name | Input | Deck | Framework | Weights status (checked 2026-12-20) | License | Updated | Reported strength (source's own caveats) | Fit for us |
|---|---|---|---|---|---|---|---|---|
| riccont/crai `A-hog26-v2900` | RoyaleSim state, via their own `obs.py` | Hog 2.6 (Evo Cannon, Evo Skeletons, Hero Musketeer) | PyTorch, 1.5M params | In repo, `checkpoints/A-hog26-v2900.pt` 6.0 MB, HEAD 200 | Apache-2.0 | 2026-12-20 | 89.4% vs their generalist over 1,000 games per matchup; "simulator results ... not against live players" | **Opp** (same stack, pins royalesim 0.1.71); partial **Teach** for Hog EQ |
| RoyaleFish 12.67M (`B-general-12m-424k`, `C-furnace-graveyard-v862`, `H-minion-giant-28*`) | RoyaleSim league; loader `royalefish12m/load.py` | Generalist + 3 specialists | PyTorch | In repo, 51.3 MB each, HEAD 200 | Apache-2.0 | 2026-11-26 | Specialists 66-77% vs their generalist; known **command-delay bug** in the 24-Nov models | **Opp** (RoyaleSim-trained generalist; needs an adapter) |
| RoyaleFish V4 (`A-hog26-v995`, `-v1881`, `B-general-v275`) | FirstLight V4 native engine (16.635) | Hog 2.6, generalist | PyTorch, ~17.5M | In repo, 67.6 MB each, HEAD 200 | Apache-2.0 | 2026-11-26 | TowerBench (preview): v275 1233, v1881 1142 | Idea (needs the native engine) |
| FirstLight Zero (`firstlight-zero-v1450.pt` + every 50th) | FirstLight native engine (Null's Royale 15.535.13) | **3.0 X-Bow mirror only**, level 11 | PyTorch, 1.17M (`XbowNet`) | In repo, 31 files of 4.7 MB, HEAD 200 | Apache-2.0 | 2026-11-04 | 97.5% vs a 16.8M IL model over 40 games (model vs model, engine only) | **Idea / Teach** for X-Bow (5 of 8 cards shared; different engine) |
| FirstLight CR (General, IL, Active IL, Hog26 specialist 1/2) | Native engine; JSON-lines policy service | Any deck (122 cards); Hog 2.6 specialists | PyTorch, 48.4 MB each | In repo, HEAD 200 | Apache-2.0 | 2026-12-02 | Author reached Hall of Fame with the Hog specialist ("author-reported account achievement") | Idea; IL dataset (252k replays) is the reusable part |
| Superbaaaaber cr-rl PPO 724M (`ppo_step724051358.pt`, `bc_v2_ft3.pt`) | Own private engine; 32x18 grid | Many decks; demo is Graveyard | PyTorch, ~35.4M | GitHub release `weights-2026-10-31`: 141.6 MB + 58.8 MB. The README's Entity v2 release link returns **404** | MIT | 2026-12-16 | Wins 92-98 of 100 vs their IL model; TowerBench (preview) 1319, #3 | Opp / Idea (engine not public) |
| GolemSmash v1/v2 (willyy5) | crforge; ONNX | Golem specialist, "also plays all 200 decks" | ONNX, 8.5-8.9M | HF `golemsmash_v2.onnx` 36.4 MB, range 206 | MIT | 2026-12-14 | TowerBench (preview) #1, 1542 | Opp only via a crforge bridge |
| Buttercup (beeahk) | crforge-resimulated replays; 32x18 grid; no screen reader | Evo E-Barbs / Battle Ram / Giant Skeleton (claims many decks) | PyTorch, 32.6M | HF `buttercup-e8.pt` 130 MB, range 206 | Custom attribution licence ("other") | 2026-12-06 | ~11k trophies with search and hard-coded rules that are **not** released; "expect it to play noticeably worse" | Idea; Teach is hard (gate/card/576-tile heads ≈ ours, but different obs) |
| ClashFormer v4 / v2 (azygod) | crforge Schema 4; 32x18 | Many decks | PyTorch, 13.4M/net (v4), 9.28M (v2) | HF, 53.6 MB `v4_policy_best.pt`, range 206 | Apache-2.0 | 2026-12-08 | 92.5% vs crforge ScriptedBot, 25% vs Buttercup (40 decks, "local estimate") | Idea; dataset `azygod/clash-royale-aligned-replays` |
| Light Probe v3/v7 (axiomgitt) | **Reads game memory** (MuMu emulator) | Graveyard | PyTorch, ~67.7 MB | HF, range 206 | MIT | 2026-12-18 | TowerBench (preview) 1146; README: "not perfect yet" | **Out of scope** (memory reader on the official client) |
| KataCR (wty-yy) StARformer / DT | Screen pixels (YOLOv8 + OCR) | Hog 2.6 (card classifier only covers 2.6 Hog) | **JAX**, Linux + NVIDIA only | Google Drive folders load (HTTP 200, titled with model names) | MIT | 2024-06 | Total reward −4.7±3.1 over 20 episodes; abstract: "defeating built-in AI opponents" | Perc (detection dataset); policy too weak and too old |
| sathyabamablack/clash-royale-agent | Own headless sim, 64 unit tokens | Fixed deck | PyTorch, 0.85M | In repo, `checkpoints/ppo/final.pt` 3.4 MB, HEAD 200 | MIT | 2026-12-05 | 99.6% vs a **random** bot (1,000 games) | Idea (hackathon) |
| Cochon123 policy-bc v3..v9 | Offline BC on replays | Many | PyTorch, 3-20 MB | HF, range 206 | none stated | 2026-11-01 | "offline metrics, not measured game win rates"; joint card+cell accuracy 12.76% | Idea |
| Proxv/clash-royale-ai-checkpoints | unknown (`.npz`, Kaggle code zip) | unknown | unknown | HF, 6.6 MB `.npz`, no model card | none | 2026-11-09 | none stated | Dead end (no card) |

Screen-playing projects **without** trained policy weights (architecture references only):

| Name | How it plays the real screen | Policy | License | Updated | Note |
|---|---|---|---|---|---|
| Pbatch/ClashRoyaleBuildABot | ADB screenshots, ONNX detectors | Rule-based bots | MIT | 2026-12-09 | Its unit detector outputs a **64x36 half-tile grid**, the same grid as our action head |
| anishhchitnis/crownzero | Build-A-Bot screen reader, then rebuilds the board in **RoyaleSim** and searches 6 s ahead | Search + BC prior | none | 2026-10-31 | Closest public architecture to our live bridge |
| itzik123/ClashRoyaleAi | CV bridge into its own C++ engine | Recurrent PPO + 1-ply search | MIT | 2026-11-19 | No weight assets in its releases |
| bytelabs-oss/clash-jev | ADB H.264 stream | "Nothing is trained to play" | MIT | 2026-10-14 | Perception and timing reference |
| houseworthe/claude-royale | Screenshots + LLM agents | LLM (no weights) | MIT | 2026-01-25 | 1000+ trophies, ~7 s latency |
| EzraGil08/ClashGPT | Screen capture, YOLOv11 + SORT | MaskablePPO; large assets on Google Drive (not verified) | none | 2026-06-01 | Fixed Giant/Graveyard deck |
| shawnxu0407/Clash_Royale_agent | scrcpy + YOLOv8 + ResNet + OCR | Offline transformer | MIT | 2025-08-28 | No weight links |
| 0xCyberstan/Royale-RL | BlueStacks screen, CV | Decision Transformer, "not pre-trained" | none | 2025-08-20 | 11-card vision only |
| Jaso1024/Real-Time-Strategy-RL | BlueStacks screen | 3 PPO agents (TensorFlow) | none | 2023-06 | Historical |
| RoyaleGym/RoyaleBot | Patched **Null's Royale** client (private server only) | Your own RoyaleLearn bot | MIT | 2026-12-10 | Never touches the official app |

## Details with quotes

### vegetableleaf/ClashAI (the named lead)

- The repo ships code only. README: "checkpoints and datasets are not in this repository, so training needs an initial
  checkpoint and a replay pool of your own".
- It trains on the public stack and describes the same decks as our brief: "trains a Clash Royale agent for the X-Bow
  control deck ("icebow")", with `icebow/` and `hogeq/` folders. It also says: "Some models in RESULTS.md were trained
  with other engines, which are not part of this repository."
- RESULTS.md lists Ranked results with no artifacts, for example "CLXVI on Ranked | 150 | 64/150 (42.7%)" and "Marks up
  to CLX | 4,499 | 2,317 W, 2,182 L; trophies 14,060".
- Releases: **0**. One tag, `research-frozen-2026-08-26`. The account's other public repos are BenPad, Claude_TradeBot,
  `cr-memory-reader` ("一个可以从皇室战争内部抓取对战数据的程序", a tool that pulls battle data from inside the game; not
  a policy), highway, a KataCR fork and PCB_BizCard. The account has no gists.
- HuggingFace: a user `vegetableleaf` exists (fullname "bz", created 2026-10-31) with `"numModels":0,"numDatasets":0`. I
  cannot confirm it is the same person. HF model search for "icebow", "xbow", "royalesim" and "royalegym" finds nothing
  from this account. **Conclusion: none of the R-series, gen_v3.1 or Mark CXXIV-CLXVI weights are public.**

### riccont/crai: Hog 2.6, trained in our stack

- `pyproject.toml` pins "royalesim==0.1.71", "royalegym[all]==0.1.37", "royalelearn[torch]==0.5.28" and
  "royaleimitate[replays]==0.2.18". These are the same engine and gym we use, two minor versions back. It is the only
  public checkpoint built directly on them.
- Status line: "Over 1,000 games per matchup without early information it beats the generalist 89.4% of the time on meta
  decks". The caveat: "These are simulator results against this project's own opponents, not against live players."
- It models the real delay: "A card lands 21 ticks (about 1 second) after the tap, for both sides."
- Fit: as an opponent it needs its own observation builder (`src/hog26/obs.py`) and nothing else, because the engine is
  the same. As a teacher for Hog EQ, only the Hog Rider, Skeletons, Ice Spirit and Log habits transfer. Our deck has
  Earthquake and no Musketeer or Cannon. Its placement head is not our 36x64 grid.

### RoyaleFish (fabiospalla9-tech; TowerBench author name "Sen_normal")

- New 12.67M generation: "a self-play league in RoyaleSim at about **23,000-30,000 games per hour**". Their table is
  "Measured in RoyaleSim".
- Known bug: "the published 12.67M models were trained without the intended command delay." Only v3634 claims "a real
  **1.5 s command delay**".
- The older V4 models need "**A native battle engine, which you have to supply yourself.**"
- Usage policy: "RoyaleFish must never be used in the real game."
- Fit: `B-general-12m-424k.pt` is a RoyaleSim-trained **multi-deck** opponent, which makes it a useful sparring partner
  and evaluation anchor beside crai.

### FirstLight Zero / FirstLight CR / FL-Royale (Jaasssoooonnnnn)

- Zero: "After 1,450 training rounds, the 1.17M-parameter model beats a 16.8M-parameter imitation model that was trained
  on 193,530 top ladder games." The result table: "IL Model Everlight | 16.8M | ... | v1460 | 97.5%", over 40 games.
- Deck: "X-Bow, Hero Knight, Evo Archers, Evo Tesla, Skeletons, Electro Spirit, Fireball and The Log". The model card
  says "3.0 X-Bow mirror only, level 11". It shares x_bow, tesla, knight, skeletons and the_log with our deck. It has no
  tornado, ice_wizard or rocket.
- Engine: it needs "native battle engines for version 15.535.13". FirstLight CR builds them from a user-supplied client:
  "Null’s Royale 15.535.13 / arm64-v8a". The Zero README says it "doesn't connect to official servers".
- FirstLight CR strength claim: "The author reached Hall of Fame on an account using the Hog specialist". Their own
  caveat: "It is an author-reported account achievement, separate from the fixed model-versus-model evaluations above."
- Fit: the best public **X-Bow** knowledge source. Its training history (when Tesla and X-Bow use emerged; temperature
  0.5 "about 66 Elo" better than 1.0) is directly useful as design input. Using its weights as a teacher would mean
  porting its feature builder onto royalesim states.

### TowerBench (crforge Elo leaderboard)

- Repo: "Public checkpoints from different projects play each other on 200 meta decks; simulator only, never the real
  game."
- **The live page carries a banner: "PREVIEW | Not real results."** Read every rating below as provisional.
- Overall order (Dec 20): GolemSmash v2 1542, GolemSmash 1506, cr-rl PPO 724M 1319, RoyaleFish v275 1233, FirstLight
  Everlight 1210, RoyaleFish v3634 1195, Light Probe v7 1146, RoyaleFish v1881 1142, Buttercup 1142, SF-Net 1140,
  RoyaleFish 12M 1109, FirstLight General 1074, ClashFormer v4 950, Q7 844.
- There are per-deck tables for **X-Bow** and **Hog EQ**. In the Hog EQ table GolemSmash v2 is first at 1647 ("22 / 0").
  The X-Bow table's element ids list golemsmash-v2, golemsmash, crrl-ppo-724m and royalefish-v275 first. The very small
  per-deck samples make these numbers weak.

### Buttercup, GolemSmash, ClashFormer, cr-rl (crforge or private-engine family)

- Buttercup: "this model was around 11k trophies with about level 13-14 cards". Its outputs match our head shape
  ("Wait / play / ability gate, card choice, 576-tile placement"). The caveat: "Buttercup was never tested without them,
  so expect it to play noticeably worse than it did on ladder." "them" means the unreleased search, Hog and Goblin
  Barrel reflexes, and tower-finisher rules. Also: "The model only decides. It does not read the game screen or tap the
  device".
- GolemSmash: "Strong Golem specialist. Standalone ONNX policy (`16.635.8`, Level 11) — also plays all 200 decks from the
  same checkpoint."
- ClashFormer v4: "vs **`Buttercup 32.6M` (1135 Elo):** **25.0%**", described as a "local estimate, not an official
  TowerBench rating".
- cr-rl (Superbaaaaber): "对「模仿人类高手的模型」100 局赢 92–98 局；对 2.48 亿步时的自己赢约 58%" (vs the human-imitation
  model, 92-98 wins per 100 games; about 58% vs itself at 248M steps). The engine is not included: "这里**不含**游戏引擎源码"
  (the game-engine source is not included here).

### KataCR (wty-yy), the 2024 baseline

- arXiv 2504.04783 (2025-04-07) abstract: "non-embedded offline reinforcement learning training strategy using visual
  inputs"; "successfully defeating built-in AI opponents".
- The README results row reads "总奖励（测试20回合） | −4.7±3.1" (total reward over 20 test episodes). The card classifier
  covers only Hog 2.6 cards: "仅对2.6速猪卡牌进行分类". It runs on JAX, Linux only.
- The Drive links load as pages titled with the model names (StARformer_3L, DT_4L, detector1_v0.7.13.pt). I did not
  download anything. HF `zxc-smith/KataCR` only holds 29-byte placeholder `.pt` files.
- Fit: the generative detection dataset (`wty-yy/Clash-Royale-Detection-Dataset`, MIT) is the reusable part. crownzero
  uses it to train a new YOLOv8. The policy itself is weaker than anything above.

### Perception that matches our grid

- Build-A-Bot ONNX on HF `PBatch23888/clashroyale` (MIT): "Detects units on the `18 × 32` tile arena directly on a
  half-tile (`64 × 36`) grid without bounding boxes", with input screenshots of "`368 × 652` RGB". That is the same 36x64
  half-tile lattice as our action cells, so detections map onto cells without resampling.
- crownzero shows the pattern end to end: it "plays the real game through Build-A-Bot's screen reader. Everything runs on
  a laptop CPU." Its recordings log perception failures (phantom Bombers, tower troops misread) that a live bridge will
  meet too.

### Out-of-scope notes

- Light Probe reads process memory: "**Rootless** (default): reads MuMu's memory from Windows, read only." Its HF card
  says "Do NOT use them on Ladder or in online matchmaking." Memory reading of the official client is outside our "no
  detection bypass" scope. I list it only for completeness.
- RoyaleBot and FirstLight run on a **patched Null's Royale** client (a private server), not the official app.

## The simulator packages (royalesim / royalegym)

- **royalesim** 0.1.73 (uploaded 2026-12-18; 64 versions on PyPI since 0.1.10). Summary: "RoyaleSim: deterministic,
  integer-only Clash Royale battle engine (Rust, PyO3 binding)". Licence: `MIT AND Apache-2.0`. RoyaleSim README: "MIT
  License, except some engine code adapted from an Apache-2.0 project, which keeps that licence". THIRD_PARTY_NOTICES
  says that project is **crforge** ("the parts ported from crforge, which remain under the Apache License"). This shared
  lineage is why crforge-trained bots are conceptually close to our engine. Wheels: cp310-abi3 for macOS x86_64/arm64,
  manylinux x86_64/aarch64 and win_amd64, about 7 MB each.
- **royalegym** 0.1.38 (2026-12-17), MIT, "RoyaleGym: reinforcement-learning environments for Clash Royale, over the
  RoyaleSim battle engine". The README badges show "Gymnasium + PettingZoo", "tick: 50 ms, 20 per second" and "action
  space: 2305 moves".
- **Publisher**: GitHub organisation **RoyaleGym** (repos RoyaleSim, RoyaleGym, RoyaleLearn, RoyaleBot; RoyaleImitate and
  RoyaleViser ship as wheels in RoyaleGym releases). The PyPI author fields are empty. Docs:
  https://royalegym.github.io/RoyaleGym/ ; there is also a Discord.
- **No pretrained policy ships.** The RoyaleGym git tree has no `.pt`, `.onnx` or `.safetensors` files. What it gives you
  is a set of scripted opponents (`ladder()`: noop, random, first-affordable, defend, push, and so on), RoyaleLearn
  (PPO), and RoyaleImitate ("Cloning a Bot", from a HF replay dataset). Their documented clone result: "my clone vs
  defend: 45-5-0 over 50 games. win rate 90.0%". The README warns that "a bot that learns only by trial and error, from
  nothing, doesn't get far."
- **Stated sharing policy (FAQ)**: "A bot strong enough for Ranked (15,000 trophies and up) that anyone can download
  becomes a cheating tool on Supercell's ladder, so those bots stay private." There is a `/checkbot` Discord gate before
  sharing. This explains why the strongest public RoyaleSim weights are research-grade specialists.

## Ranking for our use

1. **riccont/crai `A-hog26-v2900`**: same engine and gym, Apache-2.0, small (1.5M), delay-correct. Use it as a fixed
   evaluation opponent and league member. It is also a partial Hog teacher for the Hog EQ deck. Adapter cost: their
   `obs.py` on our royalesim battle.
2. **RoyaleFish `B-general-12m-424k` (plus v3634)**: RoyaleSim-trained multi-deck opponents (Apache-2.0). Mind the
   command-delay bug; prefer v3634 or re-gate under our delay.
3. **FirstLight Zero v1450**: the only public X-Bow policy, and the evidence that self-play alone learns the X-Bow mirror.
   Use it for design ideas now. Use it as an X-Bow teacher only if its `XbowNet` features are ported to royalesim
   (different engine, 3 of our 8 cards absent).
4. **crforge family (GolemSmash v2, cr-rl PPO 724M, Buttercup, ClashFormer v4)**: the strongest public weights by the
   (preview) TowerBench, MIT or Apache for most. Using them means a crforge bridge or a state translator from royalesim.
   Their 576-tile grid would need mapping to our 36x64 half-tiles.
5. **Build-A-Bot ONNX detectors**: not a policy, but a direct perception fit (64x36 output grid).
6. **KataCR, Cochon123, sathyabamablack, Proxv**: ideas or datasets only.

**Single best recommendation:** wire `riccont/crai A-hog26-v2900` (and the RoyaleFish 12M generalist) into our royalesim
evaluation as fixed, versioned opponents. Keep training our own transformer for the X-Bow and Hog EQ decks; no public
policy can replace it. Borrow FirstLight Zero's X-Bow findings and Build-A-Bot's 64x36 detector for the live bridge.

## Gaps and dead ends

- No public weights for vegetableleaf's R-series, gen_v3.1 or Mark CXXIV-CLXVI (GitHub releases 0, gists 0, HF
  `vegetableleaf` with 0 models). The README states its checkpoints are not in the repo.
- Superbaaaaber's README links a release `entity-v2-106780410` (Entity v2, 13.3M); the release API returns **404**. Only
  `weights-2026-10-31` exists.
- Not verified: the X-Bow per-deck TowerBench numbers (I only extracted the order, and the page is marked PREVIEW);
  EzraGil08's Google Drive assets; itzik123 weights (none in its release assets); SF-Net and Q7 sources; whether the
  RoyaleFish 12M loader imports royalesim directly (I relied on its README).
- No weights: Hasty-CR ("no trained weights"), aminiformer ("the trained weights and the tuned settings stay private"),
  ethan-mcgee/clash-ai Piggies EQ ("Checkpoints and data stay outside the repo"), larkindaniel, clash-jev, claude-royale.
- HF Spaces: no playable agent, only toy or static pages. Kaggle: no Clash Royale playing model found. Other papers are
  older and have no released checkpoints I could find: IJCAI 2019 SEAT and arXiv 2012.12186 (oracle-planner imitation).
- Every strength number here is self-reported and mostly simulator vs simulator. Only Buttercup (about 11k trophies,
  with unreleased helpers) and FirstLight (Hall of Fame, author-reported) claim real-ladder results. Several authors
  explicitly forbid ladder use.

## Sources

- https://github.com/vegetableleaf/ClashAI (README, RESULTS.md, releases, tags); https://api.github.com/users/vegetableleaf/repos ; https://huggingface.co/api/users/vegetableleaf/overview
- https://pypi.org/pypi/royalesim/json ; https://pypi.org/pypi/royalegym/json
- https://github.com/RoyaleGym/RoyaleGym ; https://github.com/RoyaleGym/RoyaleSim (README, THIRD_PARTY_NOTICES.md) ; https://github.com/RoyaleGym/RoyaleLearn ; https://github.com/RoyaleGym/RoyaleBot
- https://royalegym.github.io/RoyaleGym/faq/ ; https://royalegym.github.io/RoyaleGym/clash-royale/cloning-a-bot/ ; https://royalegym.github.io/RoyaleGym/quickstart/
- https://github.com/riccont/crai (README, pyproject.toml, tree)
- https://github.com/fabiospalla9-tech/RoyaleFish (README, tree)
- https://github.com/Jaasssoooonnnnn/FirstLight-Zero (README, checkpoints/README.md, docs/evaluation.md, docs/training_history.md)
- https://github.com/Jaasssoooonnnnn/FirstLight_CR (README, checkpoints/README.md, docs/training_history.md) ; https://github.com/Jaasssoooonnnnn/FL-Royale
- https://github.com/Superbaaaaber/Attention-is-all-you-in-ClashRoyale-need (README, releases)
- https://huggingface.co/willyy5/GolemSmash ; https://huggingface.co/beeahk/buttercup-clash-royale-ai-model ; https://huggingface.co/azygod/clashformer-v2 ; https://huggingface.co/axiomgitt/clash-royale-graveyard-ai ; https://huggingface.co/Cochon123/clash-royale-ai-artifacts ; https://huggingface.co/PBatch23888/clashroyale ; https://huggingface.co/Proxv/clash-royale-ai-checkpoints ; https://huggingface.co/zxc-smith/KataCR
- https://github.com/ofthevalley/towerbench ; https://ofthevalley.cc/towerbench/
- https://github.com/wty-yy/KataCR (README, Drive links HEAD) ; https://export.arxiv.org/abs/2504.04783
- https://github.com/axiomgitt/Light-Probe-Clash-Royale-AI ; https://github.com/Pbatch/ClashRoyaleBuildABot ; https://github.com/anishhchitnis/crownzero
- https://github.com/hastylmao/Hasty-CR ; https://github.com/Aminiwow/aminiformer ; https://github.com/ethan-mcgee/clash-ai ; https://github.com/itzik123/ClashRoyaleAi ; https://github.com/voonhous/crforge ; https://github.com/sathyabamablack/clash-royale-agent
- https://github.com/bytelabs-oss/clash-jev ; https://github.com/houseworthe/claude-royale ; https://github.com/EzraGil08/ClashGPT-Autonomous-Clash-Royale-Artificial-Intelligence ; https://github.com/shawnxu0407/Clash_Royale_agent ; https://github.com/0xCyberstan/Royale-RL-A-Reinforcement-Learning-Agent ; https://github.com/Jaso1024/Real-Time-Strategy-RL-Clash-Royale ; https://github.com/larkindaniel/clash-royale-agent
- HF search APIs: https://huggingface.co/api/models?search=clash-royale , /api/spaces?search=clash%20royale , /api/datasets?search=clash%20royale
