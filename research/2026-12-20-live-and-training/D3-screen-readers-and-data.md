---
title: "D3: public Clash Royale HUD readers and learnable data"
date: 2026-12-20
status: draft
---

# D3: Clash Royale HUD readers and public data

## Question

A) Which public tools or models read the Clash Royale HUD from a phone screenshot? The HUD elements are the 4 hand cards and the next card, elixir, the timer and overtime, tower HP, crowns, and whether a unit is ours or the enemy's. For each we want the method, the weights, the licence and the layout it assumes.
B) What public data could a bot learn from? This covers replays with placements and timing, the official API battle logs, video datasets, and official card art for a hand classifier, together with the terms on each.

Method: GitHub through read-only `gh api` / `gh search`, the HuggingFace Hub API (metadata, READMEs and a first-rows sample only), the Kaggle dataset-view API, and curl for public pages. No weights, datasets or archives were downloaded. All fetches were made on 2026-12-20. "Verified" means fetched today. Anything else is marked.

## A. HUD readers

| Name | Reads | Method | Weights/link status | License | Updated | Notes |
|---|---|---|---|---|---|---|
| **Pbatch/ClashRoyaleBuildABot** + HF `PBatch23888/clashroyale` | Hand 4 + next card (+ ready/grey), elixir 0-10, timer m:ss + overtime, 6 tower HP (exact digits) + tower level, ally/enemy units on an 18x32 tile grid, screen state (lobby/battle/end) | Card: 128-D CNN embedder + cosine match to 183 card-art vectors + Hungarian assignment. Digits: 3 small CTC CNNs (ONNX/OpenVINO). Units: MobileNetV4 tile-probability net, 110 classes x 2 sides. Buttons: YOLO26n | HF repo **200 OK**. ONNX files: units 16.3 MB, card embedder 1.2 MB, embeddings 110 KB, tower HP 0.87 MB, timer 218 KB, elixir 210 KB. SHA-256-checked by `clashroyalebuildabot install` | **MIT** (repo and HF card) | repo push 2026-12-09; HF 2026-12-09 | Input is a 368x652 screenshot. Tap geometry is 720x1280. Units were measured only on synthetic frames (79% recall, 91% precision). No crown reader: crowns follow from tower HP = 0. Best current option |
| **wty-yy/KataCR** (arXiv 2504.04783) | Hand 4 + next (**2.6 Hog deck only**), elixir total (PaddleOCR), timer (PaddleOCR), units + side ("bel") + health bars (YOLOv8 x2), "-1..-4" elixir-spent pop-ups (ResNet) | ResNet card classifier, ResNet pop-up classifier, PaddleOCR, 2 YOLOv8 detectors, 150+ classes | Google Drive **200 OK**: `CardClassification-checkpoints`, `ElixirClassification-checkpoints` (each holds folder `010`, dated 6/6/24), `detector1_v0.7.13.pt` | **MIT** (repo) | last push 2024-06-06 | Phone was 1080x2400 (ratio 2.22). `constant.py` also has crop boxes for ratios 2.16 and 2.13. The "elixir classifier" reads the -1..-4 pop-ups, **not** the elixir bar. Needs Linux, V4L2, JAX, PyTorch and Paddle |
| **0xCyberstan/Royale-RL** | Hand cards, tower HP, elixir, game state | MobileNetV2 hand classifier, EasyOCR + template matching, YOLO enemy detector | `.pt` named in README; host not checked | none declared | 2025-08-20 | Trained on 11 cards only |
| **bytelabs-oss/clash-jev** | Hand, elixir, next card, troops, tower HP, clock | OpenCV + a small self-trained net | not checked | MIT | 2026-10-14 | LLM-driven bot. HUD method described only briefly |
| **AmarSaini/Clash-Royale-AI-Card-Tracker** | Opponent card plays and opponent elixir estimate | 2 CNNs (`testNet.model` 20 MB, `testNet2.model` 15 MB, in repo) | in repo | Apache-2.0 | 2019-11-08 | Stale: 2019 card pool |
| **pyclashbot/py-clash-bot** | Menus, buttons, battle state | Template matching (195 reference PNGs) | in repo | "Dual License" (custom) | 2026-12-18 | Farming bot. Not a full HUD reader |
| **SudhishNeel/clash-royale-detection** (HF dataset) + model `SudhishNeel/clash-royale-detector` | Arena units, 208 classes; hand-graded crops | YOLO labels from video; crops at 568x896 | dataset **200 OK**, 17 GB | `other` (not read) | 2026-10-15 | Arena only, no HUD. Could add real-frame training data for unit detection |
| Roboflow Universe card sets (e.g. `evgeny-9crvq/cards-clash-royale`) | Card / unit detection | Varies | **403 to automated fetch** | unverified | unverified | See Gaps. Nothing is verified |

## B. Data

| Source | Contains | Placements+timing? | Access/limits | Terms | Notes |
|---|---|---|---|---|---|
| **HF `A1A2CV3/IL_Replay_1115`** | 156,160 1v1 replays (Nov 4-15 2026): Ranked Ultimate/Royal/Grand Champion + Grand Challenge 10-12 wins. 10,976,839 card plays + ability activations. Decks, card levels, tower troops, final tower HP, crowns | **Yes**: `replay_tick_20hz`, `time_seconds`, `side`, `card_key`, `raw_x/y`, `native_x/y`, `grid_x/y` on the 18x32 arena | Public, ungated. 70 files, 563 MB parquet | `license: other`. Apache-2.0 covers "original contributions" only. Upstream source not stated | Best placement data. No continuous state, opening hands or card cycle |
| **HF `VanguardX101/IL_Replay`** | 252,238 replays, 17,836,160 actions. Same schema family | Yes (in `payload_json` and the actions table) | Public, 109 files, 1.89 GB | No licence field | Used by FirstLight_CR. Its importer format is `royaleapi-battle-actions.v1`, which hints at RoyaleAPI origin |
| **HF `azygod/clash-royale-aligned-replays`** | 1,920,703 simulator-aligned state-action transitions from 28,800 matches; 156 meta decks; 173-card attribute catalogue | Yes: tile action `y*18+x` on an 18x34 grid, perspective-canonicalised | Public, 0.29 GB | Apache-2.0 | Derived from IL_Replay_1115 via a C++ simulator approximation |
| **HF `Cochon123/clash-royale-replays`** | 15,420 raw RoyaleAPI replay HTML captures + cleaned subset (1,592 accepted battles) | Yes: `data-t` tick, `data-x/y` map markers, `data-s` side | Public, 3.36 GB | Says MIT, but content was scraped from `royaleapi.com/data/replay` | Provenance risk (see Gaps on RoyaleAPI terms) |
| **HF `chrisrca/clash-royale-tv-replays`** | TV Royale frame dumps at about 10 fps, 540x960 PNG, all 31 arenas | Placements not labelled; must be inferred from video | Public, **1.88 TB** | MIT label on Supercell gameplay footage | Good unlabeled real frames for HUD/unit reader training and evaluation |
| **wty-yy/Clash-Royale-Replay-Dataset** (GitHub) | Offline-RL episodes (`*.npy.xz`, about 5 MB each), folders `fast_hog_2.6`, `golem_ai` | Fused perception features from video | Repo 2.09 GB | No licence, no README | 2024. Two decks only |
| **wty-yy/Clash-Royale-Detection-Dataset** | 4,654 unit slices / 154 classes; card crops (2.6 Hog only); elixir pop-up crops | n/a | GitHub, 601 MB | MIT | Sprite source for synthetic training (BuildABot reuses it) |
| **Official Clash Royale API** (developer.clashroyale.com) | `/players/{tag}/battlelog`: type, battleTime, arena, gameMode, team/opponent with crowns, king/princess tower HP, cards with levels, `elixirLeaked` | **No placements, no timings**: result-level only | Free JWT key bound to whitelisted IPs. Rate-limited (numbers not public without login) | API terms = Supercell Fan Content Policy | Battle schema comes from a third-party client's types, since the official swagger needs a login |
| **Kaggle `bwandowando/clash-royale-season-18-dec-0320-dataset`** | 37.9M ladder matches (Dec 2020), from the official API | No: decks and results only | 22.3 GB | **CC BY-NC-SA 4.0**, "don't monetize" | Stale (2020 meta) |
| **Card art: official API `iconUrls`** (`api-assets.clashroyale.com/cards/300/...png`) | Official card art PNG, about 138 KB each | n/a | Sample URL **200 OK**, image/png, last-modified 2026-03-17. Listing needs an API key (`/v1/cards`) | Supercell copyright, under the Fan Content Policy | Cleanest source of art for a hand classifier |
| **Card art: `RoyaleAPI/cr-api-assets`** | `cards/` 208, `cards-150` 204, `cards-75` 204, `*-gold` 145 (evolution art) | n/a | GitHub, 192 MB | No licence ("NOASSERTION") | "Please clone this repo and not use these assets directly as if it's a CDN." |
| **Card art: `smlbiobot/cr-assets-png`** | PNGs extracted from the APK | n/a | GitHub | No licence | 2018, stale |
| **Supercell Fan Kit** (fankit.supercell.com) | Official fan assets | n/a | 200 OK (JS app; contents not enumerated) | Fan Content Policy | Unverified whether it holds per-card art |

## Details with quotes

### BuildABot (HUD reader of choice)
- Scope: "the units on the field, tower health, the time left, elixir, the cards in your hand and the current screen." (docs/bot-state.md)
- Cards: "A card the game adds later needs only its art's vector, not a new model". The embedding file "contains 183 art vectors (regular cards, `<card>_ev1` evolutions, and `blank` for empty slots)". The art itself is **not** shipped: "the art itself doesn't."
- Ready flag: "A card is ready to play when the middle of its art is in colour rather than grey."
- Elixir: "a small CNN, elixir_digits.xml, reads it. The number fades out for a moment each time elixir ticks over … then the elixir comes from how far the bar's pink fill reaches."
- Timer and overtime: "reads the crop as `m:ss`, with a `+` in front in overtime". Classes are "blank + `0123456789:+`".
- Tower HP: "Each tower's health bar has its exact HP written on it in the game's own font, and a small CNN … reads all six towers' crops in one batch". Filtering: "HP never goes up: a higher reading is ignored, unless readings stay higher for a second". Rubble: "only with neither number nor bar for 2 seconds is it rubble (0 HP)".
- Team side: output channels are "`2 * i` = ally, `2 * i + 1` = enemy" over "110 unit classes".
- Unit accuracy caveat: "It has only been measured on synthetic frames so far (79% of units found and 91% of reports right); on real battles it misses some units".
- Layout: "Designed specifically for Clash Royale screenshots resized to `368 × 652` with the standard portrait HUD layout." The tap file reads "Positions on the device's screen, 720x1280 pixels". Confidence gate: "Digit readers skip low-confidence readings (`< 0.8`)".
- Licence: the HF card says "MIT — see ClashRoyaleBuildABot". The repo README adds: "The use of this bot in connection with Supercell Oy's Clash Royale game is strictly prohibited."

### KataCR (verify-not-trust lead): confirmed, with narrower scope than the lead implies
- Card classifier: "Classifies only 2.6 Cycle Hog Rider cards". Elixir classifier: "Classifies only elixir numbers -1, -2, -3, -4". These are pop-ups, not the bar.
- The elixir total and the timer come from PaddleOCR (`visual_fusion.py`: `elixir = self.ocr.process_part3_elixir(...)`, `time = self.ocr.process_part1(...)`).
- Layout: "my mobile screen resolution is `1080x2400` with an aspect ratio of `2.22` … If you need to use a different resolution, please modify the `part{idx}_{ratio}`". `constant.py` includes `'part1_2.16'`, `'part2_2.16'` and `'part3_2.16'`.
- Paper (arXiv 2504.04783v1), detector table: "YOLOv8-x 85.3 90.7 80.4 66.8 35.9 68 31 ✓" (AP50 / P50 / R50 / mAP / mAP(S) / FPS / FPS(T)), measured on their own real-video validation set. The paper gives no per-HUD-element OCR accuracy.
- Weights: the Drive folders load (HTTP 200) and the folder listing shows a dated checkpoint subfolder. Individual file sizes are not visible without downloading.

### Replay data
- IL_Replay_1115: "156,160 1v1 replays and 10,976,839 card plays and ability activations". "Actions use a 20 Hz clock." Limits: "Original random seeds, opening hands, card cycles and continuous battle states are absent." Licence: "The original documentation and licensable compilation work are available under Apache License 2.0." Provenance hint: "The original IL_Replay importer expects `royaleapi-battle-actions.v1`".
- Sample action row (datasets-server first-rows): `replay_tick_20hz: 175, time_seconds: 8.75, side: 'team', kind: 'play_card', card_key: 'goblin-drill', grid_x: 3, grid_y: 23`.
- Cochon123: "Raw and cleaned Clash Royale battle replays captured from RoyaleAPI via the clash-royale-ai collector pipeline." Request URL pattern: `https://royaleapi.com/data/replay?tag=...`.
- chrisrca: "Frame-by-frame gameplay recordings (~10 fps) from Clash Royale's TV Royale, covering all 31 arenas." "**Resolution**: 540x960".

### Official API and Supercell terms
- Developer portal (from its JS bundle): "The token is bound to rate limitations and specified IP addresses, so you will need a web server to fetch data from the API". The "API Terms and Conditions" section reads: "See the Fan Content Policy page for detailed information."
- Fan Content Policy (last updated September 27, 2023). Scope: it "governs your use of Supercell Oy's ("Supercell") copyrights and trademarks from our games, including any related fan kits". **Key clause:** "You may not use Supercell Assets on or in connection with any Fan Content that promotes or contains cheats, hacks, exploits, automation software, bots, mods". Also: "You cannot create new products or content based on Supercell Assets" and "Be non-commercial." Enforcement: "We will not give warnings for violations of this Policy."
- Kaggle S18: "I did a simple pipeline that gets data from the official Clash Royale API". "please don't monetize this dataset." Licence field: CC BY-NC-SA 4.0. Last updated 2024-11-28.

## Recommendation for our use

| HUD element | Pick | Why / adaptation |
|---|---|---|
| Hand 4 + next card (+ ready) | **BuildABot `card_embedder.onnx` + `card_embeddings.npz`** | Covers the full card pool (183 vectors, evolutions included), and new cards need only one vector. We must remap our Mi 9 SE frame (1080x2340, ratio 2.17) to the 368x652 crop geometry, or re-measure `CARD_BOXES` against our own frames |
| Elixir | **BuildABot `elixir_digits.onnx`** + pink-fill fallback | The digit reader plus the bar-fill fallback handles the tick-over fade |
| Timer / overtime | **BuildABot `timer_digits.onnx`** | `+` prefix flags overtime |
| Tower HP | **BuildABot `tower_hp_digits.onnx`** + its monotone filter | Reads exact HP, with level inferred from first reading |
| Crowns | **Derive from tower HP = 0** (BuildABot rubble rule) | No public crown-counter reader was found |
| Own vs enemy units | **BuildABot `units_tiles.onnx`** (ally/enemy channels). Fall back to KataCR YOLOv8 `bel` | BuildABot's net is synthetic-only, so validate on our frames. chrisrca TV frames and SudhishNeel crops can serve as real-frame eval data |

All are MIT ONNX models that run on CPU in milliseconds. First check that matters: the layout transform from our 2.17-ratio capture to BuildABot's 368x652 frame. KataCR's `part*_2.16` boxes are the closest published geometry to our phone.

Data for placements: **`A1A2CV3/IL_Replay_1115`**, with `azygod/clash-royale-aligned-replays` if a pre-gridded version is useful. It is recent, top-ladder, and has 20 Hz ticks with arena coordinates. The official API cannot supply placements. Use it only for decks and results.

Card art: **official API `iconUrls`** if we train our own classifier. Otherwise reuse BuildABot's shipped vectors and touch no art at all.

## Gaps and dead ends

- **RoyaleAPI terms are unverified.** `royaleapi.com/tos`, `/blog/replay` and the `discuss.royaleapi.com` threads return **403** to automated fetches. I tried an archive.org copy and the session's permission check refused it, so it was not pursued. A web-search snippet claimed staff ask users not to scrape the replay tool, but I could not fetch it and do not rely on it. **A human should read the RoyaleAPI ToS before we use any RoyaleAPI-derived replay data** (Cochon123 certainly; IL_Replay probably).
- **IL_Replay upstream provenance is undisclosed.** The Apache-2.0 grant covers only the "original contributions", not the underlying game data.
- **Supercell Terms of Service** were not fetched. It is unknown what they say about bots or automation in the client. The Fan Content Policy clause above covers *assets* only.
- **Roboflow Universe**: every project page returned 403 and the API needs a key, so no Roboflow card set is verified (count, licence or quality).
- **Official API battlelog schema**: the swagger needs a login. Fields are taken from a third-party client's TypeScript types (`breno-ceribeli/royaledex`). Rate-limit numbers are not public.
- **Fan Kit**: the page loads, but it is a JS app, so I could not confirm whether per-card art is in it.
- **KataCR weight file sizes**: the Drive folders list only a subfolder; sizes were not checked without downloading.
- No published **real-battle accuracy** exists for any HUD digit reader. BuildABot gives only a confidence gate, and KataCR reports detector mAP only.
- Not checked further: FirstLight_CR, RoyaleFish and RoyaleGym (simulators and IL trainers; they consume the replay sets above), and `Cochon123/*` behaviour-cloning models.

## Sources

- https://github.com/Pbatch/ClashRoyaleBuildABot (README; `docs/bot-state.md`; `constants/screenshot.py`; `constants/device_screen.py`)
- https://huggingface.co/PBatch23888/clashroyale (API metadata + README)
- https://github.com/wty-yy/KataCR (README, README_en, `katacr/build_dataset/constant.py`, `katacr/classification/predict.py`, `katacr/policy/perceptron/state_builder.py`, `katacr/policy/visualization/visual_fusion.py`)
- https://drive.google.com/drive/folders/1Ely1gIOEOui7uHLppeS7tLXNtdkvit07 ; https://drive.google.com/drive/folders/1cuqD_WQaa4uOlzSVEqLUwGmy0XNucteU ; https://drive.google.com/file/d/1DMD-EYXa1qn8lN4JjPQ7UIuOMwaqS5w_/view
- https://arxiv.org/html/2504.04783v1
- https://github.com/wty-yy/Clash-Royale-Detection-Dataset ; https://github.com/wty-yy/Clash-Royale-Replay-Dataset
- https://github.com/0xCyberstan/Royale-RL-A-Reinforcement-Learning-Agent ; https://github.com/bytelabs-oss/clash-jev ; https://github.com/AmarSaini/Clash-Royale-AI-Card-Tracker ; https://github.com/pyclashbot/py-clash-bot
- https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115 (README, LICENSE, datasets-server first-rows of `actions`)
- https://huggingface.co/datasets/VanguardX101/IL_Replay
- https://huggingface.co/datasets/azygod/clash-royale-aligned-replays
- https://huggingface.co/datasets/Cochon123/clash-royale-replays
- https://huggingface.co/datasets/chrisrca/clash-royale-tv-replays
- https://huggingface.co/datasets/SudhishNeel/clash-royale-detection
- https://github.com/Jaasssoooonnnnn/FirstLight_CR (README) ; https://github.com/fabiospalla9-tech/RoyaleFish (README)
- https://developer.clashroyale.com/ (index + `bundle.f3a36c.js`)
- https://supercell.com/en/fan-content-policy/
- https://www.kaggle.com/api/v1/datasets/view/bwandowando/clash-royale-season-18-dec-0320-dataset
- https://github.com/breno-ceribeli/royaledex/blob/main/web/src/types/player.ts
- https://api-assets.clashroyale.com/cards/300/npdmCnET7jmVjJvjJQkFnNSNnDxYHDBigbvIAloFMds.png (HEAD only)
- https://github.com/RoyaleAPI/cr-api-assets ; https://github.com/RoyaleAPI/cr-api-data ; https://github.com/smlbiobot/cr-assets-png
- https://fankit.supercell.com/ (status only)
- Attempted, blocked (403): royaleapi.com/tos, royaleapi.com/blog/replay, discuss.royaleapi.com/t/48260 and /t/48611, universe.roboflow.com project pages.
