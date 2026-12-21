---
title: "D1 — Public Clash Royale arena detectors and training datasets"
date: 2026-12-20
status: draft
---

## Question

Which publicly downloadable object-detection models, available today, detect Clash Royale units, buildings, spells or towers on a portrait phone screenshot of the arena? Which public datasets could train one? The consumer is a bot that reads a 590x1280 stream (1080x2340 native, aspect 2.17). It needs class, position and team (mine or enemy) for each unit. Our taxonomy has about 230 snake_case card names, with evolutions folded into the base card.

Method: read-only `gh api` and `gh search`, the Hugging Face Hub API, `curl` for Google Drive, arXiv and Kaggle, and one web search for Roboflow leads. No weights, datasets or archives were downloaded. HEAD requests and file listings only.

## Candidates

| Name | Type | Classes / coverage | Arch + format | Weights link status | License | Updated | Notes |
|---|---|---|---|---|---|---|---|
| **PBatch23888/clashroyale `units_tiles`** (ClashRoyaleBuildABot) | model | 110 unit classes × {ally, enemy}. Includes 2025–26 cards (goblinstein, spirit_empress, rune_giant, boss_bandit, berserker, suspicious_bush, goblin_machine, goblin_demolisher). **No spells, no towers.** Evolutions are not separate classes. | MobileNetV4 tile-grid head (no boxes): ONNX 16.3 MB plus OpenVINO IR | HF API 200. `resolve/main/units_tiles.onnx` returns 302 to the HF CDN (live). SHA-256 pinned in `install.py`. | MIT | HF 2026-12-09, repo pushed 2026-12-09 | Trained only on synthetic frames. Input is a 368×652 screenshot (16:9, 720×1280 device). Repo has 427★ and is actively maintained. |
| **SudhishNeel/clash-royale-detector** v5–v10 | model | v8/v9/v10: 187 classes (`best_185`: 185). Covers troops, buildings, spells, towers, evolutions, heroes and champions up to Oct 2026. **No team.** | YOLOv8n (v5–v9), YOLOv8s (v10). `.pt` files of 6.9–22.7 MB. Also a DINOv2-S crop classifier (`model.pt`, 88.5 MB). | HF API 200, files listed | `other` (no license name or text given) | 2026-10-15 | Input is a 568×896 arena crop at imgsz 800. Phone-frame mAP50 is 0.839 (v8). `.pt` files are pickles. |
| **wty-yy/KataCR** "YOLOv8 x2 v0.7.13" | model | About 150 detected classes (155 in `label_list.py`) as of 2024-05. Has a faction (`bel`) output for team. Misses every card released after mid-2024. | 2× YOLOv8 (the paper's best ×2 combination is YOLOv8-l). `.pt` on a patched ultralytics 8.1.24. | Both Google Drive pages return HTTP 200, titled `detector1_v0.7.13.pt` and `detector2_v0.7.13.pt`. Each page embeds a number around 87.8 M, which is probably the size in bytes. | MIT | Weights 2024-05-01, last commit 2024-06-06 | 510★, 73 forks. Trained at 1080×2400 (aspect 2.22), closest to ours. `.pt` files are pickles. |
| **wty-yy/Clash-Royale-Detection-Dataset** | dataset | 154 sprite categories (4,654 cut-out slices, each with a faction tag) plus 6,939 hand-labelled real frames (116,878 boxes) in YOLO txt with a faction column. 2.6 Hog card set. | YOLO txt and Labelme JSON. Generative pipeline in KataCR. | GitHub repo, about 600 MB | MIT | 2024-06-11 | Only public dataset that has team labels and real frames. No 2024–26 cards. |
| **SudhishNeel/clash-royale-detection** | dataset | 208 classes (every card, evolution and hero as of 2026-10-08). `synthetic_arena`: 105k frames of 568×896, 158 classes plus spells. 27.5k graded crops. YOLO labels for 6 videos. 4.1 GB of bundles. | Parquet and YOLO txt | HF API 200, files listed | `other` (unspecified). Built from YouTube footage. | 2026-10-15 | **No team labels.** Largest and most current dataset. Licence status is unclear. |
| AngelFireLA/Clash-Royale-AI | model | 144 classes, "separate classes for my troops and the enemy's". Arena 1 cards only. | YOLO11 (`yolo11n.pt` base). `best.pt` 22.7 MB, `best (1).pt` 7.9 MB, committed in the repo. | In the git tree (live) | none (no LICENSE) | 2026-12-05 | Training data mixes its own labels with Roboflow sets. Limited card scope. |
| weihaog1/The-Elixir-Optimizers | model card only | 155 classes, KataCR-based, 568×896 | YOLOv8n, `best.pt` 6.7 MB | **No weights in the repo tree** | none | 2026-03-19 | Self-reported mAP50 0.944 on KataCR synthetic data. Not obtainable. |
| AviSelvakumar/ClashRoyaleBuildABot_x_KataCR | model (fork) | Old BuildABot `units_M_480x352.onnx` (30.9 MB) plus KataCR code | ONNX in git | In the git tree | MIT | 2025-09-10 | Superseded by the PBatch tile model. |
| valaskaomer/ClashRoyaleYoloModel | model | 19 classes | YOLOv8n `best.pt` 6.3 MB | In the git tree | none | 2025-07-03 | Toy scale. |
| M-WhiteXFox/RoyaleYOLO | model | unknown (no README) | YOLO11n `yolo/model/best.pt` 5.5 MB, imgsz 640 | In the git tree | none | 2025-08-30 | `results.csv` exists but no class list was read. |
| Droused070807/clash-royale-ai-models | model | — | `cr_yolo.pt` | Files are **0 bytes** | none | 2025-11-18 | Dead. |
| Roboflow Universe projects (≈20 found by search) | dataset/model | Search snippets: 15–628 images, 32–109 classes | Roboflow-hosted | **403 for curl and for WebFetch**. No page could be fetched. | unverified | — | Leads only. See Gaps. |

## Details

### PBatch23888/clashroyale — `units_tiles.onnx` (ClashRoyaleBuildABot)
- Source: HF model card and `Pbatch/ClashRoyaleBuildABot` `detectors/unit_detector.py` and `install.py`.
- Scope: "Per-cell probabilities for **110 unit classes** across both sides (`2 * i` = ally, `2 * i + 1` = enemy, ordered by `DETECTOR_UNITS`…)"
- No boxes: "There's no box: a detection is a unit on a tile." The output is a 64×36 half-tile grid plus foot offsets. That gives tile positions directly, which suits a bot.
- Architecture: "MobileNetV4 backbone combining multi-scale features (1/8, 1/16, 1/32)."
- Training data: "Trained on synthetic battle frames composed of unit sprites pasted onto empty arenas … using game textures and the KataCR dataset".
- Limitation (the source's own caveat): "trained on synthetic frames; on real battles it may occasionally miss heavily occluded units or confuse visually similar troops". The source reports no mAP.
- Layout: "Designed specifically for Clash Royale screenshots resized to `368 × 652` with the standard portrait HUD layout". The bot code assumes "the device's screen, 720x1280 pixels". The model input is the arena strip at 5–80 % of the height (`[1, 489, 368, 3]` uint8 NHWC).
- Hosting: `install.py` pins `MODELS_REPO = "PBatch23888/clashroyale"` and records a SHA-256 for each file. The HF files are `units_tiles.onnx` (16,288,517 B) and `units_tiles.bin`/`.xml` (OpenVINO). ONNX is not a pickle, so it is safe to load.
- License: the card says `license: mit`. The repo's LICENSE is MIT (GitHub API `spdx_id: MIT`).

### SudhishNeel/clash-royale-detector and the clash-royale-detection dataset
- Scope: "The label set has 208 classes: every troop, building, spell, evolution, hero and champion." The shipped detectors are smaller: "`v10/` | YOLOv8s detector | 187".
- Accuracy (phone-frame mAP50): "v8 | 0.839 … v9 | 0.825 … v10 | 0.792". The v10 diagnosis: "92% recall. Of its errors, 43% are missed units, 48% are false positives and 9% are the wrong class."
- Input: "YOLOv8 on the 568x896 arena crop at imgsz 800". The SPEC says "the game arena only (no hand, deck bar, overlays)". Because the model sees only the arena crop, the phone's aspect ratio does not matter to it.
- Team: no ally or enemy class and no faction column. Label rows are "`class_id cx cy w h`". A search of the card and of LABELLING.md for team, ally, enemy or side found nothing relevant.
- Dataset: "`synthetic_arena` config | real-arena synthetic frames … | 105,000 frames, 158 classes + spells". The source footage is YouTube: "YouTube gameplay (pro broadcasts, top-ladder POV, card guides) is normalised to the arena frame."
- License: `license: other`, with no `license_name` or `license_link`. Treat it as **unlicensed for reuse** until the author clarifies. Every file is a `.pt` pickle.

### wty-yy/KataCR — YOLOv8 x2 v0.7.13
- Weights: "YOLOv8 x2 | detector1 v0.7.13, detector2 v0.7.13 | 2024.05.01." Both Drive pages returned HTTP 200 and serve `detector1_v0.7.13.pt` and `detector2_v0.7.13.pt`.
- Layout: "我使用的手机屏幕分辨率为 `1080x2400` 高比宽为 `2.22`" ("my phone's screen resolution is 1080x2400, height-to-width ratio 2.22"). The arena is cut out using parameters per aspect ratio (`split_bbox_params` `part{idx}_{ratio}`).
- Accuracy, from paper Table 2 (arXiv 2504.04783): "YOLOv8-l × 2 84.3 89.5 79.8 67.4 43.9 34 18". The columns are AP50, P50, R50, mAP, mAP(S), FPS and FPS(T). The validation set is "6939 manually labeled target detection images, containing 116878 target boxes". These numbers are from 2024, on that author's video streams.
- Team: "The faction … indicating the unit's allegiance. The value can be either 0 or 1, representing friendly and enemy units".
- Engineering cost: it needs KataCR's modified ultralytics ("`ultralytics.__version__ == 8.1.24`") and the two-detector combo (`combo_detect.py`). The Drive `.pt` files are pickles from a third party.

### wty-yy/Clash-Royale-Detection-Dataset
- "This dataset collects a total of 154 categories … totaling 4654 slices, used to create generative datasets."
- The slice naming `{cls_name}_{bel}_id.png` records the faction ("`bel` is the category's affiliated faction"). The hand-labelled frames are in `part2/`, as Labelme JSON plus YOLO txt.
- MIT. Last commit 2024-06-11. Both PBatch and Elixir-Optimizers reuse it.

### AngelFireLA/Clash-Royale-AI
- "a YOLO model trained on screenshots I annotated myself, mixed with public Roboflow datasets … 144 classes, with separate classes for my troops and the enemy's."
- "It only knows arena 1". There is no LICENSE, so the default is all rights reserved. The `best.pt` files are pickles.

## Ranking for our use

1. **PBatch23888/clashroyale `units_tiles.onnx`.** It is MIT, the link is live, it was updated this month, it is ONNX (no pickle), it outputs ally and enemy natively, and its card list is current to 2026.
   - Class mapping: map 110 `Units.*` names to our snake_case names. Sub-units such as golemite, lava_pup, elixir_golem_large/medium/small, phoenix_egg, goblinstein_doctor and spirit_empress_mounted map to parent cards.
   - Gaps: spells (the_log, fireball, …) and towers are not detected. They need another source (HUD/HP readers, or a second detector). There are no evolution variants, which is fine because we fold them.
   - Layout: the model expects a 720×1280-style 368×652 frame. We must remap our 2.17-aspect arena to its 489×368 strip and validate it on our own frames. The tile constants were measured at 16:9.
   - Its accuracy on real frames is unmeasured. Build a small labelled eval set from our stream first.
2. **SudhishNeel v8 YOLOv8n (187 classes) plus its dataset.** Widest class coverage, including spells, towers and heroes. It has a measured real-frame mAP50 of 0.84, and its input is an arena crop, so layout matters little.
   - Needs a team signal from elsewhere: health-bar colour, or the board half for buildings.
   - Needs a class mapping that folds `-evolution` and `-hero` into the base card.
   - Its licence is unspecified and its data comes from YouTube. Ask the author before any reuse beyond local experiments. Load the `.pt` files only in a sandbox, or convert them once to ONNX in an isolated environment.
3. **KataCR v0.7.13 plus Clash-Royale-Detection-Dataset.** MIT. Native faction output. Trained on the aspect ratio closest to ours (2.22). Real-frame AP50 is about 84.
   - Its classes are frozen at May 2024. Every 2024–26 card is missing, so it needs retraining with new sprites.
   - Two large YOLOv8 models on a patched ultralytics 8.1.24 are heavy.
   - The weights are pickles on Google Drive.
   - Its MIT dataset with team labels is the best licence-clean seed for retraining our own detector.

**Recommendation:** adopt `units_tiles.onnx` as the baseline unit and team detector now. Then add a spell and tower path. Over time, retrain our own detector on the MIT KataCR dataset with current-card sprites. Treat SudhishNeel's data as a reference until its licence is clarified.

## Gaps and dead ends

- **Roboflow Universe:** every page returned HTTP 403, to curl and to the WebFetch agent, including the search page. One web search listed leads I could not verify: `peter_batchelor1-hotmail-com/clashroyaleunits` (likely PBatch's older set), `nathan-yan/clash-royale-detection-cysig`, `yolotrain-c7s7v/clash-royale-ut3g8`, `angelfire/clash-royale-cylln`, `clashroyaledetector/clashroyale-detector`, `timmerindustry/clashroyalearena1`, `clash-royale-gl2uo/clash-royale-dynamic-detection`, `valaska/detection-of-clash-royale-units-drt16-bbfgh` and `my-workspace-0qlfe/clash-royale-bhjq1-9fj61`. A browser session or the Roboflow API (needs a key) would be needed to read their class counts and licenses.
- **GitHub searches that returned nothing relevant:** "clash royale object detection", "clash royale detector", "clash royale yolov8". "clash royale vision" found only template/HSV bots.
- **Kaggle:** a dataset search for "clash royale" returned only match, deck and card-stat tables plus card icons. There are no arena detection sets.
- **arXiv:** the only vision paper with released weights is KataCR (2504.04783). 2605.21868 (transition quality) and 2012.12186 (imitation learning) are not vision papers.
- **HF models from RL projects:** these are policy models, not detectors: `axiomgitt/clash-royale-graveyard-ai`, `Cochon123/*`, `Proxv/clash-royale-ai-checkpoints`, `beeahk/buttercup-clash-royale-ai-model`. The `chrisrca/clash-royale-tv-replays` dataset and similar ones are replay data, not detection labels.
- **Projects without a usable detector:** RoyaleGym (a simulator, with no screen detector in its tree) and crforge (a simulator). `weihaog1/The-Elixir-Optimizers` has a model card but no weights. `hero7014/KataCR-LiveLoop` and `zac-t-smith/KataCR_*` are KataCR forks with no new weights. `Droused070807` has 0-byte files.
- **Not checked:** the Baidu Pan and Gitee mirrors; the KataCR Chinese thesis PDF; Reddit and blog posts (not needed as leads).
- **Not researched (legal):** Supercell's fan-content policy on game-asset-derived datasets.

## Sources

- https://github.com/wty-yy/KataCR (API: repo, commits, README, `katacr/constants/label_list.py`, `asserts/yolov8_modify.md`)
- https://drive.google.com/file/d/1DMD-EYXa1qn8lN4JjPQ7UIuOMwaqS5w_/view
- https://drive.google.com/file/d/1yEq-6liLhs_pUfipJM1E-tMj6l4FSbxD/view
- https://github.com/wty-yy/Clash-Royale-Detection-Dataset (API: repo, commits, README.md, README_en.md)
- https://arxiv.org/abs/2504.04783 (export API abstract) and https://arxiv.org/html/2504.04783v1
- https://export.arxiv.org/api/query?search_query=all:%22clash%20royale%22
- https://github.com/Pbatch/ClashRoyaleBuildABot (API: repo, releases, tree, `default_config.yaml`, `constants/paths.py`, `constants/device_screen.py`, `detectors/unit_detector.py`, `install.py`)
- https://huggingface.co/api/models/PBatch23888/clashroyale and https://huggingface.co/PBatch23888/clashroyale/resolve/main/README.md (HEAD on `units_tiles.onnx`: 302 to CDN)
- https://huggingface.co/api/models/SudhishNeel/clash-royale-detector and its README.md
- https://huggingface.co/api/datasets/SudhishNeel/clash-royale-detection, its README.md, SPEC.md and LABELLING.md
- https://huggingface.co/api/models?search=… and /api/datasets?search=… and /api/spaces?search=… for "clash royale", "clash-royale", "clashroyale" and "royale"
- HF API for axiomgitt/clash-royale-graveyard-ai, Proxv/clash-royale-ai-checkpoints, Cochon123/clash-royale-ai-artifacts and beeahk/buttercup-clash-royale-ai-model
- https://github.com/AngelFireLA/Clash-Royale-AI (README, tree, commits)
- https://github.com/weihaog1/The-Elixir-Optimizers (`object-detection/models/MODEL_DOCUMENTATION.md`, tree)
- https://github.com/AviSelvakumar/ClashRoyaleBuildABot_x_KataCR (README, tree)
- https://github.com/valaskaomer/ClashRoyaleYoloModel (README, tree)
- https://github.com/M-WhiteXFox/RoyaleYOLO (tree, `train_2/args.yaml`, `results.csv`)
- https://github.com/Droused070807/clash-royale-ai-models (tree)
- https://github.com/RoyaleGym/RoyaleGym (README, tree)
- `gh search repos` queries: "clash royale yolo/detection/object detection/bot/ai/detector/yolov8/vision", "clash-royale", "KataCR", "clash royale reinforcement learning", "royale yolo"
- https://www.kaggle.com/api/v1/datasets/list?search=clash%20royale
- Roboflow Universe (all 403, not cited for content): the URLs listed under Gaps
