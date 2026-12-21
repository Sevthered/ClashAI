---
title: "BuildABot model I/O spec and remap for a 1080x2340 phone"
date: 2026-12-20
status: draft
---

## Summary

- **What runs, and the ONNX caveat.** BuildABot v2.0.0 does **not** run the ONNX files. It runs the OpenVINO IR copies (`*.xml` + `*.bin`) on CPU, pinned by SHA-256 in `install.py`. The `.onnx` files on Hugging Face are the FP32 originals; the IR copies are INT8 (NNCF). For `units_tiles`, `card_embedder`, the three digit readers and `buttons`, I parsed the current **IR XML topology** (not the weights) to get exact tensor names and shapes. There is **no `buttons.onnx`**: the button model exists only as IR.
- **The HF model card is partly stale.** It says `units_tiles` takes `[1,489,368,3]` and `tower_hp_digits` outputs `[n,20,11]`. The current IR takes `[1,480,352,3]` and outputs `[n,40,11]`. The ONNX commit `0f52558011` is titled "Update units_tiles.onnx to MobileNetV4-Conv-Medium (480x352 …)", so the ONNX should match the IR. **Verify each `.onnx` with `ort.InferenceSession(p).get_inputs()/get_outputs()` after download.** I did not download the `.onnx`, `.bin` or `.npz` files.
- **Input format for every model.** Each model takes a `uint8` **RGB** **NHWC** batch. Cast, scaling (and mean/std for units) and the NCHW transpose are folded into the graph. Feed raw pixels and do **not** divide by 255.
- **The reference frame.** It is a 368x652 screenshot of a 720x1280 display. The detectors crop fixed boxes from it. Only the card embedder and the button model resize their input. The unit model takes an **un-resized 352x480 crop**. The digit models paste the crop at the **top-left of a black canvas** with no resize, so glyph size must match the reference scale.
- **Their own answer for phones.** BuildABot forces `adb shell wm size 720x1280` and `wm density 240` on real phones while the bot runs (`emulator.py` L84–94; `docs/phone-connection.md` L76–79). That makes the game lay out at 16:9, so every box applies unchanged. This is **remap option A**. **Option B** is the per-box affine remap from our calibration: the board-anchored boxes use the board affine and the bottom-HUD boxes use a separate HUD scale. It is computed below.

## Models

All IR facts below come from parsing the `Parameter`/`Result` layers of `https://huggingface.co/PBatch23888/clashroyale/resolve/main/<m>.xml` (IR v11, "OpenVINO Runtime 2026.4.1"). The `Model` wrapper is `detectors/openvino_model.py`:

- L20–21: "Models take one uint8 RGB batch in NHWC layout; the cast, scaling and any transpose are folded into the graph."
- L29: `self.compiled = _core().compile_model(path, device)`, with `device: str = "CPU"` (L26).
- L58–61: the call returns output 0. `run_all` (L63–70) returns every output by name.

The frame colour order is RGB. `utils/image.py` L3–5 says "Frames are (height, width, 3) uint8 arrays in RGB order, the layout the models take. OpenCV works in BGR".

### units_tiles (unit detector)

- **Input:** `images`, `u8 [1, 480, 352, 3]` (H480 × W352), static batch 1. Graph prefix: Transpose → Convert f32 → **Subtract → Divide** (mean/std folded in) → FakeQuantize → MobileNetV4 stem.
- **Crop:** `constants/screenshot.py` L60–61: "Arena crop fed to the unit detector: 352x480 (11x15 stride-32 cells)." `UNIT_VIEW_BOX = (8, 33, 360, 513)`. `unit_detector.py` L550: `view = np.ascontiguousarray(image[None, top:bottom, left:right])`. The crop is **not resized**: the whole frame was already scaled on the device to 368x652, JPEG quality 80 (`jpeg_screen.py` L52 `QUALITY = 80`). The constructor checks that the input size equals the crop size (L245–249).
- **Outputs:**
  - `tile_probs`, `f32 [1, 220, 64, 36]`, produced by a Sigmoid. This is 110 units × {ally, enemy} on a **half-tile grid** (`sub = 2`: 64 rows = 32 tiles × 2, 36 cols = 18 × 2), with row 0 at the **top** (the enemy back line).
  - `foot_offsets`, `f32 [1, 2, 64, 36]`: the (row, col) offset of the unit's feet, in cells, from each cell's top-left corner.
- **Channel split:** L32–33: "unit i is channels 2 * i (ours) and 2 * i + 1 (the enemy's)". The constructor accepts any even channel count up to 220 and uses `DETECTOR_UNITS[:channels//2]` (L279).
- **Decode:** `UnitDetector.decode`, L499–536. It runs in order:
  1. `clear_blocked`: zero the tower tiles of each standing tower and the river rows 15–16 off the bridge columns {2,3,4,13,14,15}, on the channels of the units that are blocked there (L166–189, L427–446).
  2. `name_allies`: rename the ally channels toward deck units, with `RENAME_FLOOR = 0.05` (L233, L368–378).
  3. `name_enemies`: rename toward the opponent's known cards (L380–406).
  4. `_feet` (L448–497). Take every (channel, cell) with `probs >= OFFSET_CONF` (`OFFSET_CONF = 0.4`, `MERGE_RADIUS = 0.6  # tiles`, L228–229). Compute the foot as `(cell + offset) / sub` in tiles from the grid's top-left. Sort by score within a "foot group": the same side and transport layer, so ground/building, air, and each non-colliding entity are separate. Drop a foot that falls within 0.6 tiles of a foot already kept, or on a blocked tile. **This is greedy radius NMS on the feet. There are no boxes.**
- **Coordinates:** the tile index is `floor(foot)`, clipped to 0..31 / 0..17. Position is `Position(score, tile_col, self.ROWS - 1 - tile_row)` (L522–526): "the bot counts up from the bottom". So the **bot's y is flipped**: tile (0,0) is bottom-left, on our side. The continuous foot is `x = foot_col - 0.5`, `y = self.ROWS - 0.5 - foot_row` (L532–533), in tile-centre space.
- **Mapping to our board (option B):** use the model's top-origin `foot_row` and `foot_col` (in tiles) directly. Pixel position is `x_n = 24.0 + foot_col*57.3`, `y_n = 262.8 + foot_row*46.35`. This works because our calibration also has its origin at the enemy-side top-left. Our row index is `r = floor(foot_row)`, and BuildABot's `tile_y = 31 - r`.
- **Multi-frame smoothing** is described under Runtime and loop below.

### card_embedder + card_embeddings.npz

- **Input:** `images`, `u8 [?, 72, 56, 3]` (H72 × W56), dynamic batch. Graph: Transpose → Cast → Div → CNN. **Output:** `embeddings`, `f32 [?, 128]`. The last op is a Divide after ReduceL2, so the output is already **L2-normalised**.
- **Crop:** `CARD_BOXES`, the next card plus 4 hand cards (`screenshot.py` L12–30):
  - `NEXT_CARD_BOX = (27, 610, 55, 645)`.
  - The hand cards are `(87+66i, 546, 148+66i, 622)`: `_CARD_Y = 546`, `_CARD_INIT_X = 87`, `_CARD_WIDTH = 61`, `_CARD_HEIGHT = 76`, `_CARD_DELTA_X = 66`.
- **Resize:** `card_detector.py` L104–105: `batch = np.stack([resize(c, (width, height)) for c in crops])`. The resize goes to 56×72 and does not keep the aspect ratio. `resize()` uses `cv2.INTER_AREA` when shrinking and INTER_CUBIC when enlarging (`utils/image.py` L41–54). The 28×35 next-card crop is **enlarged**, so it uses cubic.
- **Decode** (L108–129, L149–165):
  - The cost is `art_costs = 1 - self.embed(crops) @ self.art_vectors.T` (cosine distance).
  - A card's cost is the minimum over its arts `<card>` and `<card>_ev1`.
  - The `blank` art is the "empty slot" cost, one None column per position.
  - Last frame's card and the previous next card get a bonus: `MEMORY_BONUS = 0.1` (L58).
  - `scipy.optimize.linear_sum_assignment` runs over the 5 positions × (8 deck cards + 5 None).
- **Ready / greyed check:** `_is_coloured` takes `np.mean(np.std(art, axis=2)) > self.grey_std_threshold` (threshold 5, L147) over the middle art area `(0.2w, 0.1h, 0.8w, 0.7h)` (L137–140).
- **Labels:** the npz holds keys `names` (183,) and `vectors` (183, 128) (`card_detector.py` L36–37; HF card). See Labels and names below.

### elixir_digits

- **Input:** `images`, `u8 [?, 32, 32, 3]`. **Output:** `probs`, `f32 [?, 8, 11]` (Softmax): 8 CTC steps × (blank + `0123456789`).
- **Crop:** `ELIXIR_NUMBER_BOX = (100, 618, 132, 646)` (32×28). It is pasted at the top-left of a 32×32 black canvas with **no resize** (`digit_model.py` L63–75). A crop larger than the canvas raises `ValueError`.
- **Decode:** greedy CTC (`digit_model.py` L28–47):
  - Take argmax per column, merge repeats, drop the blank (class 0).
  - A digit's confidence is its best column. The reading's confidence is the least-sure digit.
  - Accept the reading if `MIN_CONFIDENCE = 0.8` (L25) or higher.
- **Fallback:** if there is no confident number ≤ 10, `elixir_from_bar` measures the pink fill in `ELIXIR_BOX = (100, 630, 360, 641)` (`elixir_reader.py` L58–74, L81–85). Its constants are in reference pixels: `FILL_START = 4`, `PIXELS_PER_ELIXIR = 24.3`, `FILL_PROBE = 25`, `MAX_GAP = 4`. The pink test is `(r > 140) & (b > 150) & (g < 150) & (r - g > 50)` or pale pink, applied per column with a >0.5 majority (L47–50).

### timer_digits

- **Input:** `images`, `u8 [?, 40, 64, 3]`. **Output:** `probs`, `f32 [?, 16, 13]`: blank + `0123456789:+` (`timer_reader.py` L26 `CHARS = "0123456789:+"`).
- **Crop:** `TIMER_BOX = (304, 31, 368, 68)` (64×37), pasted top-left on the 64×40 canvas with no resize.
- **Decode:** greedy CTC, then the regex `(\+?)(\d):([0-5]\d)` (L27). A leading `+` means overtime. If the timer can't be read, the last reading is kept (L46–53).

### tower_hp_digits

- **Input:** `images`, `u8 [?, 32, 80, 3]`. **Output:** `probs`, `f32 [?, 40, 11]`, from the current IR. The HF card's `[n,20,11]` is stale.
- **Crops** (`screenshot.py` L43–54):
  - Princess boxes, 64×32: `left_enemy_princess (65,104,129,136)`, `right_enemy_princess (245,104,309,136)`, `left_ally_princess (65,400,129,432)`, `right_ally_princess (245,400,309,432)`.
  - King boxes, 74×32: `enemy_king (147,37,221,69)`, `ally_king (147,488,221,520)`.
  - All six go in one batch, each pasted at the top-left of the 80×32 canvas, with no resize.
- **Decode:** greedy CTC with confidence ≥ 0.8, then the `HPFilter` (Runtime and loop below).
- **Bar colour test** (`tower_hp_reader.py` L99–107):
  - Enemy pink: `(r > 170) & (g < 110) & (b > 60) & (b < 170) & (r - b > 60)`.
  - Ally blue: `(b > 190) & (r < 130) & (g > 110) & (b - r > 90)`.
  - A bar counts as present at `BAR_SHARE = 0.03` or more (L83).

### buttons (OpenVINO only, no ONNX)

- **Input:** `images`, `u8 [1, 384, 224, 3]` (H384 × W224). Graph: Convert → Multiply (×1/255) → Transpose. **Output:** `output0`, `f32 [1, 18, 1764]`. That is 4 box values plus 14 classes, over 12×7 + 24×14 + 48×28 = 1764 anchors at stride 32/16/8.
- **Metadata:** the IR's `rt_info` says it is an Ultralytics YOLO26n export, `imgsz [384, 224]`, `end2end False`, `nms None`, and **`license: AGPL-3.0 License (https://ultralytics.com/license)`**.
- **Preprocessing:** the **whole frame** is resized with `cv2.resize(image, (input_w, input_h), interpolation=cv2.INTER_AREA)` (`button_detector.py` L102–104). The resize does not keep the aspect ratio.
- **Decode** (L42–84):
  - Transpose to (N, 18). The box is `cx,cy,w,h` in input pixels. Take the class by argmax and keep `conf >= 0.5`.
  - Run `cv2.dnn.NMSBoxes(xywh, confs, 0.5, 0.45)`.
  - Normalise the outputs to [0,1] of the input.
- **Classes** (L21–36): `battle, play_again, ok, close_x, cancel, continue, claim, reload, copy_to_deck, battle_tab, cards_tab, shop_tab, clan_tab, season_tab`.
- **Screen rules** (`screen_detector.py` L82–101):
  - `battle` means LOBBY.
  - `play_again` plus `ok` means END_OF_GAME.
  - A lone centred `ok` with y > 0.78 means BYPASS_END_OF_GAME.

## Reference geometry

`constants/__init__.py` L4–5: "device_screen: positions on the device's 720x1280 screen, where it taps. screenshot: positions in the 368x652 screenshot the detectors read."

- **Screenshot size:** `SCREENSHOT_WIDTH = 368`, `SCREENSHOT_HEIGHT = 652` (`screenshot.py` L6–7). The JPEG server on the device scales the 720x1280 display to this size (`jpeg_screen.py` L172–175).
- **Board, from `device_screen.py` L16–29:**
  - The comment reads "16.64 x 13.36 px tiles from x 33.5 to 333.1 and y 79.4 to 506.9 of the 368x652 screenshot, scaled up here."
  - Display-pixel constants: `TILE_HEIGHT = 26.23`, `TILE_WIDTH = 32.56`, `N_HEIGHT_TILES = 15`, `N_WIDE_TILES = 18`, `TILE_INIT_X = 65.5`, `TILE_INIT_Y = 284.9`. Here `TILE_INIT_Y` is measured **up from the bottom** of the 1280 screen.
  - "Tile (0, 0) is the bottom-left tile."
  - The full board is 18 × 32 tiles. The ally half is rows 0–14 (`N_HEIGHT_TILES = 15` is the playable half), the river is rows 15–16, and the enemy half mirrors as `31 - y`.
- **Tile to pixel:** `tile_box()` (L38–50) converts a tile to screenshot pixels: `left = (TILE_INIT_X + tile_x * TILE_WIDTH) * sx` and `bottom = (DISPLAY_HEIGHT - TILE_INIT_Y - tile_y * TILE_HEIGHT) * sy`.
- **Tower tiles** (L73–80), inclusive (x0, y0, x1, y1), bottom origin: `left_enemy_princess (2,24,4,26)`, `right_enemy_princess (13,24,15,26)`, `left_ally_princess (2,5,4,7)`, `right_ally_princess (13,5,15,7)`, `enemy_king (7,27,10,30)`, `ally_king (7,1,10,4)`.
- **Board inside the unit crop:** the board sits at x 25.5–325.0 and y 46.4–473.9 of the 352×480 model input. The margins are left 25.5, top 46.4, right 27, bottom 6.1 px.
- **Tap positions:** `HAND_CARD_BOXES` scales the screenshot `CARD_BOXES` up to 720×1280 (L83–92).

## Labels and names

- **Unit list:** `DETECTOR_UNITS`, in `detectors/unit_detector.py` L35–147, holds 110 entries and gives 220 channels. Its order is the channel order: 97 original units, then 13 "Added 2026-11-25" units (berserker … bomb). Names are the snake_case keys of `data/game_data.json["units"]` (110 units). They are exposed as `Units.X` with `name.upper()` (`game/units.py`, built from `game_data.data()["units"]`). Indices for our deck, computed from that list:

| unit | idx | ally ch | enemy ch |
|---|---|---|---|
| hog_rider | 45 | 90 | 91 |
| x_bow | 95 | 190 | 191 |
| ice_wizard | 50 | 100 | 101 |
| skeleton (from card `skeletons`) | 84 | 168 | 169 |
| tesla | 89 | 178 | 179 |
| knight | 53 | 106 | 107 |
| ice_golem | 48 | 96 | 97 |
| ice_spirit | 49 | 98 | 99 |
| cannon | 13 | 26 | 27 |
| musketeer | 68 | 136 | 137 |

  Spells have no unit channel. `game_data.json` has `the_log` → `units: []`, and the same for `tornado` and `rocket`.
- **Card names:** these are the snake_case keys of `game_data.json["cards"]` (121 cards), for example `hog_rider`, `x_bow`, `the_log`, `ice_wizard`, `skeletons`, `tesla`, `knight`, `tornado`, `rocket`, `ice_golem`, `ice_spirit`, `minipekka`. **They match our snake_case names exactly.** Each card carries `units` (for example `skeletons` → `['skeleton']`, `ice_golem` game_name `IceGolemite`).
- **Embedding names** (`card_detector.py` L33–35): "Every card art's vector, by art name: `<card>` and, for an evolution, `<card>_ev1`", plus `EMPTY_ART = "blank"` (L29). So npz `names` = card keys + `<card>_ev1` + `blank`, 183 in total. This is inferred from the code; the npz was not opened.

## Runtime and loop

- **Runtime:** `pyproject.toml` pins `openvino==2026.4.1`, `numpy==2.3.5`, `opencv-python-headless==5.1.0.95` and `requires-python = "==3.12.*"`. It has **no onnxruntime dependency**. The bot runs **CPU only** (`compile_model(path, "CPU")`). The HF card says the ONNX files "run via `onnxruntime` on CPU or NVIDIA GPU (CUDA)". The IRs are INT8, quantized by NNCF 3.4.0 (`rt_info`); the units IR was "INT8 quantized medium MobileNetV4" (HF commit 7b67d72c1e).
- **Reported speed:** the only figure is for tower HP: "It takes a few milliseconds, even without a GPU" (`docs/bot-state.md` L48). Capture is "about 50 ms over Wi-Fi" (`jpeg_screen.py` L7). **I found no per-frame figure for `units_tiles`; measure it ourselves.**
- **Loop timing** (`bot/bot.py`):
  - L64: `MAX_FPS = 10`, with `STEP_PERIOD = 1 / MAX_FPS` on a fixed schedule. A late step resets the schedule rather than catching up (L530–536).
  - Outside a battle, `SCREEN_POLL_DELAY = 0.5` (L59).
- **Match start/end** (`screen_detector.py` L60–80, `state_reader.py` L79–89):
  - In battle means the timer is parsed with confidence **≥ 0.95** (`BATTLE_TIMER_CONFIDENCE`, L42) **and** the elixir number is ≤ 10, or the bar's pink is showing.
  - Otherwise the button detector classifies the screen. LOBBY, END_OF_GAME or BYPASS_END_OF_GAME count as "between battles", and the tower, timer, card, tracker and opponent memory is `reset()`.
  - An UNKNOWN screen keeps the memory, in case the elixir bar was only hidden for a moment.
  - The docs add: "If a king tower falls, the battle is over" (`tower_hp_reader.py` docstring).
- **Tower HP filter** (`HPFilter`, `tower_hp_reader.py` L118–163):
  - A reading above the cap is ignored.
  - HP never rises, unless readings stay higher for `RECOVER_SECONDS = 1.0`.
  - A drop needs the next reading to confirm it. A drop larger than `BIG_DROP = 1000` must hold for `CONFIRM_SECONDS = 0.3`.
  - A princess tower with neither number nor bar for `RUBBLE_SECONDS = 2.0` becomes rubble (0 HP).
  - Levels come from the first full-HP readings of the princess towers.
- **Unit tracker** (`unit_tracker.py`):
  - Hungarian matching of detections to tracks, with `GATE = 2.5`, `RENAME_COST = 1.0` and `SIDE_COST = 2.0`.
  - Coasting `MAX_COAST = 0.6` s, smoothing `POSITION_WEIGHT = 0.7`, `SPEED_WEIGHT = 0.4`, `CONF_WEIGHT = 0.5`, and `MAX_SPEED = 3.0` tiles/s.
  - A unit is reported after `CONFIRM_HITS = 2` or once `INSTANT_CONF = 0.7` is reached (L346–347, L486–489).
  - Side and name come from scores summed over frames.

## Remap plan for 1080x2340

### Option A (BuildABot's own route): `wm size 720x1280` + `wm density 240`

- Run `adb shell wm size 720x1280` and `adb shell wm density 240`. Restore afterwards with `wm size reset` and `wm density reset` (`docs/phone-connection.md` L76–85).
- The game then lays out at 16:9. Capture the 720×1280 logical display and resize it to 368×652 (INTER_AREA). Every box above then applies **unchanged**, and so do the 720×1280 tap coordinates.
- Costs:
  - The game reloads on each change.
  - Our Mi 9 SE native calibration (tile 57.3 × 46.35 at (24.0, 262.8)) no longer applies while the override is on.
  - We must confirm that scrcpy captures at the override size and that taps map to it.
- This is the lowest-risk way to get in-distribution inputs, because all six models were trained on that layout.

### Option B: per-box affine remap, from our native calibration

There are two scale families, because a 2.17 screen fits the arena to the **width** while the HUD scales differently:

- **Board affine.** It is used for the units crop and the tower-HP boxes, which are drawn in the world:
  - `x_ref = 33.5 + (x_n − 24.0)·0.290401` and `y_ref = 79.4 + (y_n − 262.8)·0.288242`.
  - Inverse: `x_n = 24.0 + (x_ref − 33.5)·3.44351` and `y_n = 262.8 + (y_ref − 79.4)·3.46931`.
- **Bottom-HUD scale.** It is isotropic, at 0.325658 ref px per native px:
  - It is fitted from the card spacing, 66 ref px versus 202.67 native px.
  - It is anchored where hand card 0's centre (117.5, 584) sits on ours, at (337, 2130).
  - Two checks agree: the next-card centre comes out at (102, 2264) against our measured (100, 2265), and the elixir row centre at y 2288 against our ~2285. The 10-elixir fill end lands at x 1041.7 against our bar end at 1041.

The table gives native boxes (1080×2340), then stream boxes (590×1280: x·0.546296, y·0.547009), then what to do with the crop:

| box | ref (368×652) | native | stream 590×1280 | then |
|---|---|---|---|---|
| UNIT_VIEW_BOX (board) | (8,33,360,513) | (−63.8, 101.8, 1148.3, 1767.1) | (−34.9, 55.7, 627.3, 966.6) | crop with black fill out of frame, `cv2.resize` to **352×480** INTER_AREA |
| left_enemy_princess (board) | (65,104,129,136) | (132.5, 348.1, 352.9, 459.2) | (72.4, 190.4, 192.8, 251.2) | resize to 64×32, paste top-left in 80×32 |
| right_enemy_princess | (245,104,309,136) | (752.3, 348.1, 972.7, 459.2) | (411.0, 190.4, 531.4, 251.2) | 64×32 → 80×32 |
| left_ally_princess | (65,400,129,432) | (132.5, 1375.1, 352.9, 1486.1) | (72.4, 752.2, 192.8, 812.9) | 64×32 → 80×32 |
| right_ally_princess | (245,400,309,432) | (752.3, 1375.1, 972.7, 1486.1) | (411.0, 752.2, 531.4, 812.9) | 64×32 → 80×32 |
| enemy_king (board) | (147,37,221,69) | (414.8, 115.7, 669.7, 226.7) | (226.6, 63.3, 365.8, 124.0) | 74×32 → 80×32 |
| ally_king (board) | (147,488,221,520) | (414.8, 1680.4, 669.7, 1791.4) | (226.6, 919.2, 365.8, 979.9) | 74×32 → 80×32 |
| NEXT_CARD_BOX (HUD) | (27,610,55,645) | (59.1, 2209.8, 145.1, 2317.3) | (32.3, 1208.8, 79.3, 1267.6) | resize to 56×72 (INTER_AREA) |
| hand card 0 (HUD) | (87,546,148,622) | (243.3, 2013.3, 430.7, 2246.7) | (132.9, 1101.3, 235.3, 1229.0) | 56×72 |
| hand card 1 | (153,546,214,622) | (446.0, 2013.3, 633.3, 2246.7) | (243.7, 1101.3, 346.0, 1229.0) | 56×72 |
| hand card 2 | (219,546,280,622) | (648.7, 2013.3, 836.0, 2246.7) | (354.4, 1101.3, 456.7, 1229.0) | 56×72 |
| hand card 3 | (285,546,346,622) | (851.3, 2013.3, 1038.7, 2246.7) | (465.1, 1101.3, 567.4, 1229.0) | 56×72 |
| ELIXIR_NUMBER_BOX (HUD) | (100,618,132,646) | (283.3, 2234.4, 381.5, 2320.4) | (154.7, 1222.2, 208.4, 1269.3) | resize to 32×28, paste in 32×32 |
| ELIXIR_BOX bar (HUD) | (100,630,360,641) | (283.3, 2271.3, 1080, 2305.0) | (154.7, 1242.4, 590, 1260.9) | resize to 260×11; then the fill constants hold |
| TIMER_BOX, candidate 1 (board-anchored) | (304,31,368,68) | (955.5, 94.9, 1080, 223.2) | (522.0, 51.9, 590, 122.1) | resize to 64×37, paste in 64×40 |
| TIMER_BOX, candidate 2 (top-right, HUD scale) | (304,31,368,68) | (883.5, 95.2, 1080, 208.8) | (482.6, 52.1, 590, 114.2) | 64×37 → 64×40 |

**Unit crop as one warp.** The unit view can also be built in one warp: `M = [[0.290401, 0, 18.5304], [0, 0.288242, −29.3499]]` maps native (x, y) to model-input (u, v). Use `cv2.warpAffine(native, M, (352, 480), borderValue=0)`. Cropping first and then resizing with INTER_AREA aliases less at this ~3.4× shrink.

**Caveats for option B:**
1. **The unit crop's left and right margins fall outside our frame**, by about 64 and 68 native px. They become black. On the reference frame those margins are real side-UI pixels, which is mild out-of-distribution input at the edge columns.
2. **The timer position on our phone is unmeasured.** The top HUD on a tall phone is probably anchored to the top or the safe area, not to the board. Measure the timer and pick a box so its glyphs come out about the reference size, 64×37 px of crop.
3. **The digit models do not rescale.** A crop resized to the wrong scale, or larger than the canvas, misreads or raises.
4. **The button model resizes the whole frame without keeping the aspect ratio.** Ours is 0.4615 against the trained ~0.565. Letterbox first: pad the width to 2340 × 0.5644 ≈ 1321 (about 120 px of black each side), then resize to 224×384. Test whether that beats a plain resize.
5. **Their frames are JPEG q80 of an on-device downscale.** Ours are a scrcpy H.264 decode. Expect small domain shifts; verify reads on recorded frames before trusting the thresholds (0.8 / 0.95 / 0.4).
6. **The bar and colour thresholds are in RGB**, as are the boxes' pixel constants. Our stream is RGB too, so no swap is needed. If frames are ever loaded with OpenCV, convert BGR to RGB.

## Licence text

**README, "Legal Disclaimer ⚖️"** (`README.md` L91–95), quoted exactly:

> This open-source bot is intended solely for **educational and research purposes**. It is not affiliated with, authorized, or endorsed by Supercell Oy. **The use of this bot in connection with Supercell Oy's Clash Royale game is strictly prohibited.** Such use may violate Supercell Oy's Terms of Service and may result in penalties such as account suspension or termination.
>
> The author and contributors of this project do not assume any responsibility for your use of this bot. While this bot primarily affects only the account it is run on, it may still harm the competitive gameplay experience of other players. By using this software, you acknowledge that you are solely responsible for your actions and any consequences that may arise from your use.

**README, L47 (contributors section):** "You are welcome to modify and distribute this project under the terms of the applicable open-source license, provided you give appropriate credit to the original authors. If you develop this project further, please ensure to acknowledge the original project and provide the corresponding credits."

**`LICENSE.md`:** MIT License, "Copyright (c) [2022] [Peter Batchelor]", with the standard MIT permission and warranty text.

**HF model card licence lines:** the front matter has `license: mit` and `library_name: onnx`. The body says: "## License / MIT — see [ClashRoyaleBuildABot](https://github.com/Pbatch/ClashRoyaleBuildABot/blob/main/LICENSE.md)." The card's limitations line says: "Designed specifically for Clash Royale screenshots resized to `368 × 652` with the standard portrait HUD layout."

**Flag on the button model:** `buttons.xml` `rt_info` embeds `license: AGPL-3.0 License (https://ultralytics.com/license)` and `author: Ultralytics`. This is the Ultralytics YOLO26n export metadata. The model card's MIT table does not list `buttons`. Treat `buttons` as possibly AGPL-3.0, and ask before we ship or redistribute it.

## Sources

- github.com/Pbatch/ClashRoyaleBuildABot @ HEAD (pyproject `version = "2.0.0"`), read via `gh api …/contents`:
  - `clashroyalebuildabot/constants/{screenshot,device_screen,__init__}.py`
  - `detectors/{openvino_model,digit_model,unit_detector,card_detector,elixir_reader,timer_reader,tower_hp_reader,button_detector,screen_detector,state_reader,unit_tracker}.py`
  - `utils/image.py`, `bot/bot.py`, `emulator.py`, `jpeg_screen.py`, `install.py`, `game/{units,cards}.py`, `data/game_data.json`
  - `docs/bot-state.md`, `docs/phone-connection.md`, `README.md`, `LICENSE.md`, `pyproject.toml`
- huggingface.co/api/models/PBatch23888/clashroyale (revision sha f485dc2d99, last modified 2026-12-09); `/tree/main?expand=true`; `/commits/main`; `README.md` (model card).
- IR topology XML only (no weights): `units_tiles.xml`, `card_embedder.xml`, `elixir_digits.xml`, `timer_digits.xml`, `tower_hp_digits.xml`, `buttons.xml`. They were parsed for Parameter/Result shapes, the first layers and `rt_info`.
- Remap numbers were computed from the reference constants above and the calibration in the brief. They have not been verified on a real frame.
