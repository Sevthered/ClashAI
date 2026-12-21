---
title: "D8 — Seeing spell casts anywhere on the board from screen frames"
date: 2026-12-21
status: draft
---

## Question

How can the live agent see spell casts anywhere on the board from 720x1280 phone frames: which spell, when, where and
which side cast it? The output feeds the opponent card-cycle and elixir tracker (`pipeline/live/opp_plays.py`, whose
docstring names this gap: "spells without bodies (Fireball, Zap, Log, Arrows, Rocket, ...) are invisible to the unit
detector, so the estimate runs HIGH by their cost") and the policy's board tokens.

Method: read-only. GitHub REST API and raw.githubusercontent.com for READMEs, class lists, config files and dataset
metadata (no images or weights downloaded). Hugging Face API for model and dataset cards. Clash Royale Fandom wiki
through its MediaWiki API (wikitext of 25 spell and mechanic pages). arXiv HTML of the KataCR paper. Supercell's Fan
Content Policy and Terms of Service pages. Local reads of `models/buildabot/.../game_data.json` and
`detectors/unit_detector.py`. No frames or user data left the machine.

Tags: **VERIFIED** = I read the primary source. **INFERRED** = my reasoning or a secondary source; check before relying on it.

## Summary

- **No public source answers the question as asked.** No dataset or detector labels *spell cast events* with a
  side. The closest are per-frame boxes of spell visuals: KataCR (MIT, 2024 game version, 17 spell-like classes) and
  SudhishNeel's detector and dataset (licence "other", Oct 2026, spell classes but **no team**). Roboflow Universe
  could not be read (HTTP 403 to every fetch).
- **Correction to our own premise:** BuildABot's unit detector *does* have one spell class, `giant_snowball`, as an
  ally/enemy channel pair (VERIFIED, `DETECTOR_UNITS`). It also sees the bodies of spawn-spells (goblin from Goblin
  Barrel or Goblin Curse, barbarian, royal_recruit, skeleton from Graveyard).
- **Side attribution is easier than it looks.** The agent knows its own casts from its action log. Any spell
  seen without a matching own cast in the last ~2 s is the opponent's. Projectile spells fly from the caster's King's
  Tower (VERIFIED for Fireball and Goblin Barrel). The Log, Barbarian Barrel and Royal Delivery can only be cast on the
  caster's side (VERIFIED, wiki).
- **No verified opponent card-name popup, elixir-cost popup or cast marker.** KataCR's labels show the
  elixir-cost popup only on the player's own side (1,493 vs 0 boxes) and deploy clocks on both sides (1,978 vs 1,023)
  (VERIFIED, label counts). SudhishNeel's labelling rules mention on-field "card-name text" and "name captions", but
  nothing says whether they show for the opponent's spells. **Settle this on our own recorded frames first**: it
  is a one-hour check and the cheapest possible signal if it exists.
- **The 0.5 s loop is too slow for short spells.** Zap stuns for 0.5 s and is "too quick to see" even for a
  video labeller (SudhishNeel). Arrows, Fireball, Rocket and Snowball are visible for roughly 1–3 s in flight. Area
  spells last 3–9 s (Earthquake 3 s, Freeze 4 s, Goblin Curse 6 s, Poison 8 s, Graveyard 9 s). A spell reader needs
  ~4–8 fps on a cheap path, not 2 fps.
- **Recommendation:** first (2–3 days, ~0 ms CPU) build an *event inference* layer from signals we already read:
  own-action subtraction, tower-HP drop signatures, group deaths inside a spell radius, and spawn-spell bodies. Second
  (6–9 days, ~15–30 ms CPU INFERRED), train our own small spell-only detector on our own recorded frames plus
  KataCR spell slices pasted synthetically. Third, use SudhishNeel's YOLOv8n only as a local, offline pseudo-labeller
  to speed up labelling, never shipped.
- **Validation:** event-level recall and precision per spell, plus side accuracy and latency, on hand-labelled
  recorded matches held out by match, with our own casts labelled automatically from the action log.

## 1. Labelled datasets with spell or effect classes

### wty-yy/Clash-Royale-Detection-Dataset (KataCR's dataset) — MIT

- Licence: MIT, "Copyright (c) 2024 wty" (VERIFIED, LICENSE). Last push 2024-06-11 (VERIFIED, GitHub API).
- Contents (VERIFIED, README_en.md and the git tree):
  - `images/segment/<class>/<class>_<bel>_<id>.png`: **4,654 cut-out slices over 154 categories** (README; the
    tree has 4,808 files including backgrounds). `bel` 0 = friendly, 1 = enemy.
  - `images/part2/...`: **6,966 Labelme JSON + 6,972 YOLO txt** hand-labelled arena frames, the validation set. The
    paper reports 6,939 images and 116,878 boxes (VERIFIED, arXiv 2504.04783).
  - Card-classification and elixir-classification crops (2.6 Hog Cycle only).
- Image size: source videos 590x1280 (YouTube 720p) or 1080x2400. The arena crop ("part2") is 568x896, and the
  generator renders at 576x896 (VERIFIED, `Clash Royale dataset annotation.md`, `constant.py`, `yolov8/cfg.py`).
- Game version: footage dated 2021-05 to 2024-04 (VERIFIED, folder names and the annotation log). There is nothing
  for Void, Goblin Curse, Vines or the 2025–26 cards.
- How spells are labelled (VERIFIED, annotation doc and `label_list.py`):
  - The annotation doc says: "Spells (13): `zap`, `giant-snowball`, `rage`, `the-log`, `arrows`, `earthquake`,
    `clone`, `tornado`, `fireball`, `freeze`, `poison`, `rocket`, `lightning`", labelled as the `object` type with a
    `belong` bit.
  - `spell_unit_list` = `arrows, clone, earthquake, fireball, freeze, giant-snowball, goblin-barrel, graveyard,
    lightning, poison, rage, rocket, skeleton-king-skill, tesla-evolution-shock, tornado, zap`. Also in
    `unit_list`: `the-log`, `barbarian-barrel`, `royal-delivery`, `mirror`, `zap-evolution`, `goblin-ball`, `bomb`,
    `axe`, `dirt`.
  - **Projectile vs area is a layer split, not a label split.** `flying_unit_list` holds the in-flight
    spells (`arrows, fireball, giant-snowball, goblin-barrel, lightning, rocket, tornado, zap`, layer 2, drawn over
    units). Ground spells (`earthquake, freeze, poison, rage, clone, graveyard, royal-delivery, the-log, ...`) are
    layer 0, drawn under units. The `movement` state marks spells as `attack` vs `norm` (for example "`fireball`
    'norm/attack'", meaning flying vs exploding). Buff states on units (`freeze`, `slow`, `rage`, `clone`) record
    what a spell did to a troop.
  - Spell slices were cut frame by frame from dedicated recordings. Examples: `WTY_20240222_8spells` (tornado,
    giant-snowball, clone, earthquake, rage, zap, arrows, royal-delivery) and `WTY_20240227_miners` (lightning,
    freeze, poison, graveyard, rocket), cut by hand and then with SAM (VERIFIED, annotation log).
- Spell slice counts in `images/segment` (VERIFIED, git tree; format "total (friendly/enemy)"): fireball 37
  (19/18), the-log 34 (25/9), rocket 21, goblin-barrel 21, poison 14, giant-snowball 11, earthquake 10, zap 9, rage 9,
  royal-delivery 9, barbarian-barrel 8, tornado 7, lightning 7, arrows 6, freeze 5, graveyard 3, clone 2, mirror 0.
  Every class without a split listed is enemy-side only.
- Hand-labelled boxes per spell in the validation set, `annotation_v0.14.csv` (VERIFIED; friendly, enemy): fireball
  212/52, the-log 601/50, barbarian-barrel 0/76, zap 0/6, poison 0/101, rage 0/267, tornado 0/28, rocket 0/20,
  goblin-barrel 0/23, arrows 3/27, royal-delivery 0/9, earthquake 0/69, giant-snowball 0/10, mirror 0/5, lightning
  0/9, freeze 0/12, graveyard 0/29, tesla-evolution-shock 0/20. Clone has no row. These counts are too small to train
  on directly, but useful as a test set and as slices.
- IP note: MIT covers wty-yy's work. The pixels are Supercell game art cut from gameplay (see §4).

### KataCR (wty-yy/KataCR) — MIT

See §2. It defines the class list above (`katacr/constants/label_list.py`) and the generator (`generation_config.py`)
(VERIFIED).

### SudhishNeel/clash-royale-detection (HF dataset) — licence "other", unspecified

This is the most current set with spell labels. It is already in D1 for units; here are the spell facts (VERIFIED,
dataset card and LABELLING.md, last updated 2026-10-15):

- 208 classes, "every card, evolution and hero as of 8 Oct 2026". Spell classes in `data.yaml` include `arrows,
  barbarian-barrel, clone, earthquake, fireball, freeze, giant-snowball, goblin-barrel, graveyard, lightning, poison,
  rage, rocket, royal-delivery, the-log, tornado, zap, giant-snowball-evolution, goblin-barrel-evolution, goblin-curse,
  vines, void, zap-evolution, party-rocket, barbarian-barrel-hero`.
- "Spells are classes: poison, earthquake, graveyard, rage, freeze, arrows, the-log, barbarian-barrel and so on label
  the spell's area or projectile. **Fireball explosions and tornado swirls are not labelled.**"
- "No examples yet: `zap` and `zap-evolution`: too quick to see. `rocket`, `vines`, `heal-spirit`: parked, because in
  gameplay footage they are a blur, a ground effect or tiny." Mirror has no class ("spell, no unit").
- **No team labels.** Frames are a 568x896 arena crop. The source is YouTube footage, and the frames themselves
  are not stored for the video labels.
- Synthetic batch `train-b3-*`: "4,000 frames with 1-3 spells each … Area spells (rage, poison, freeze, graveyard,
  earthquake, arrows, void, goblin-curse) are pasted as see-through overlays under the units …; the-log, barrels,
  snowball and axe are pasted like units." Only 416 trusted spell tracks came from real video.
- Licence risk: `license: other` with no text (VERIFIED). Derived from third-party YouTube videos. Treat it as
  not usable for training anything we keep, unless the author clarifies.

### Pbatch research repo

Pbatch's public GitHub repos (VERIFIED, `/users/Pbatch/repos`) include `ClashRoyaleBuildABot` and nothing named
"Research" for Clash Royale. Hugging Face `PBatch23888` has the model `clashroyale` (what we use) and no Clash Royale
dataset (VERIFIED, HF API). I found **no public Pbatch spell work**. One VERIFIED nuance: the 110-class detector's
`DETECTOR_UNITS` includes `giant_snowball` (a spell projectile), plus `bomb` and `skeleton_barrel`.

### Roboflow Universe — NOT READ

Every page fetch returned HTTP 403, and a plain curl gets only the JS shell, so I verified no class list or licence.
Search snippets (INFERRED, unverified) name some sets with spell-like classes:

- `yolotrain-c7s7v/clash-royale-ut3g8`: "Fireball_Card, Fireball_Troop, Fireball_Placing"
- `sonixs-workspace/clash-royale-default-deck`: "enemy-fireball, enemy-arrows"
- `school-d8ksc/clashroyale-wazgq`: log, snowball, poison

Most others label **cards in hand**, not board effects. Roboflow Universe licences vary per project (often CC BY
4.0). Each needs a manual check in a browser, and the frames are still Supercell IP. These are small hobby sets and
low value next to KataCR.

### Other repos checked (VERIFIED, READMEs)

FirstLight_CR, RoyaleGym, vegetableleaf/ClashAI, shawnxu0407/Clash_Royale_agent (KataCR-style generator),
RoyaleFish, Hasty-CR and AmarSaini's Card-Tracker: none has spell detection from pixels. bytelabs-oss/clash-jev states
the same gap we have: "Enemy spells leave no troop, so the opponent elixir estimate runs high."

## 2. Pretrained detectors that cover spells

| Detector | Spell coverage | Input | Licence | Age | Fit for us |
|---|---|---|---|---|---|
| KataCR YOLOv8-l ×2, `detector1/2 v0.7.13` (Google Drive) | 13 spells + barrels, royal-delivery, graveyard, with `bel` (side) in the label. `mirror`, `tesla-evolution-shock` and `zap-evolution` are excluded from detection (`invalid_units`) | 576x896 arena crop, imgsz 896 | Repo MIT. Trained with a modified Ultralytics YOLOv8 (AGPL-3.0, so INFERRED obligations on the code) | 2024-05-01; game state of early 2024 | Too heavy for Mac CPU at 0.5 s. Paper: 34 FPS for ×2 on an RTX 4090 (VERIFIED). Two YOLOv8-l models on CPU would be hundreds of ms (INFERRED). No 2025–26 spells. |
| SudhishNeel v8 YOLOv8n (`v8/best.pt`, 187 classes) | Spell areas and projectiles as listed in §1; no zap, rocket or vines examples; fireball explosions not labelled | 568x896 crop, imgsz 800 | "other", unspecified; Ultralytics (AGPL) weights; pickled `.pt` | 2026-10-15 | Phone-frame mAP50 0.839 overall (VERIFIED, card); no per-spell numbers. **No side.** OK as a local offline pseudo-labeller. Do not ship. |
| BuildABot `units_tiles.onnx` | `giant_snowball` only, plus spawn-spell bodies | 368x652 | MIT | 2026-12 | Already running. |

KataCR overall validation results (VERIFIED, paper Table): YOLOv8-l ×2 AP50 84.3, mAP 67.4, mAP(S) 43.9.
YOLOv8-l ×3 AP50 85.2, mAP 68.8. There are no per-spell figures.

## 3. In-game visual cues when the opponent casts

| Cue | Evidence | Status |
|---|---|---|
| Projectile spells (Fireball, Rocket, Arrows, Goblin Barrel, Snowball) fly from the caster's **King's Tower**, with travel time | Fireball: "travel time of a few seconds, depending on how far it is sent from the King's Tower". Goblin Barrel: "launched from the opposing King's Tower" | VERIFIED (wiki) for Fireball and Goblin Barrel; INFERRED for the rest |
| Shadow on the ground under a flying spell or barrel | Goblin Barrel: "deploy it when the shadow of the Goblin Barrel is 2 tiles above the Crown Tower". Rocket: "Aim … at the shadow" | VERIFIED (wiki) |
| Landing-location effect for Goblin Barrel; Mirror shows "a visual indicator" | Goblin Barrel: "the visual effects will reveal its location". Mirror: "A Mirror appears on the ground with the new card" | VERIFIED (wiki) |
| Own-side-only spells: The Log, Barbarian Barrel, Royal Delivery | "It can only be deployed on the player's own side" | VERIFIED (wiki) |
| Lingering area visuals: Poison 8 s, Earthquake 3 s, Freeze 4 s, Goblin Curse 6 s, Graveyard 9 s (spawns start after 2.2 s), Royal Delivery 3 s delay, Vines 2 s with 0.9 s deploy (Mar 2026), Tornado 1.05 s | Wiki card pages | VERIFIED (durations); the look of each area is INFERRED |
| Deploy clock on enemy deploys | KataCR labels: `clock` 1,978 friendly / 1,023 enemy | VERIFIED (labels). Whether spells show a clock: UNKNOWN |
| Elixir-cost popup ("-3") | KataCR labels: `elixir` 1,493 friendly / **0** enemy | VERIFIED (labels). INFERRED: shown only for own plays |
| Opponent card name or caption near the cast point | SudhishNeel's rules list "Card-name text, deploy clocks, see-through placement previews" and "name captions" as on-field things they leave out | VERIFIED that such text exists in some footage. UNKNOWN whether it appears for opponent casts in normal ladder play (it may be a broadcast or replay overlay). **Must test on our frames.** |
| Placement or radius preview | Tornado: "use dragging … as the exact area of effect will be visible" | VERIFIED as the *caster's own* preview. No evidence the opponent sees it (INFERRED: not shown) |
| Team-coloured area tint (red or blue ring for enemy or ally spells) | None found | UNKNOWN; check on frames |

Bottom line: the reliable cues are the projectile from the King's Tower and its shadow, the explosion or area visual,
own-side-only placement, and side effects on units (§5). Card-name captions would be a gift if they exist. Check the
recorded frames before building around them.

## 4. Synthetic-data route (KataCR-style paste)

Feasibility by spell type (INFERRED, backed by what KataCR and SudhishNeel actually did, which is VERIFIED):

- **Easy (object-like sprites):** The Log, Barbarian Barrel, Goblin Barrel, Giant Snowball, Royal Delivery box,
  Rocket and Fireball in flight. Both projects paste these like units. KataCR has 7–37 slices each.
- **Workable (translucent area overlays):** Poison, Earthquake, Freeze, Rage, Graveyard, Void, Goblin Curse, Arrows
  volley. SudhishNeel pastes them "as see-through overlays under the units". KataCR draws ground spells on layer 0
  under units. Needs alpha-correct cut-outs, which a median-background difference gives you.
- **Hard:** Zap and Lightning (sub-second flashes, "too quick to see"), the Fireball explosion and the Tornado swirl
  (not labelled by SudhishNeel), Freeze's blue tint on units (a state of the unit, not an object: KataCR models it as a
  `freeze` state on each unit), and Clone (duplicates of units). These need real frames, or a different signal (§5).
- **Not applicable:** Mirror has no visual of its own beyond the copied card.

Sprite assets and licences:

- KataCR slices: MIT for wty-yy's work, but the pixels are Supercell game art cut from gameplay (VERIFIED, README).
  They come from the 2024 game version and are mostly enemy-side.
- APK-extracted PNGs (for example `smlbiobot/cr-assets-png`: no licence, last push 2018, VERIFIED). Supercell's ToS
  forbids users to "Reverse engineer, decompile, disassemble … or to obtain any information from the Service … using any
  method not expressly permitted" (VERIFIED). **Do not use APK extraction.** Rendered effects are particle
  systems, so static sprites would not match the screen anyway (INFERRED).
- Supercell Fan Content Policy (VERIFIED, last updated 2023-09-27): use of Supercell Assets is "limited to
  displaying, identifying and discussing", and "You can't modify Supercell Assets without our express permission".
  Training a private model on our own screenshots is not addressed. Keep every derived dataset and model **private
  and local, never redistributed** (INFERRED risk position, not legal advice).
- ToS also prohibits "automation software, emulators, bots …" (VERIFIED). This governs the whole project, not just
  this feature, and it stays the operator's call (memory note `live-game-bridge-scope.md`).
- Best source for slices: **cut-outs from our own recorded frames**, from the current game version and our device's
  rendering. Background is the per-pixel median over a match with units masked (SudhishNeel's method) or a
  pre-battle frame.

Assessment: synthetic paste is a good *bootstrap* for 12–15 spell classes in 1–2 days of tooling. The detector still
needs a few hundred real labelled spell frames from our own matches to close the sim-to-real gap (INFERRED, consistent
with both projects keeping real-label validation sets).

## 5. Non-vision and indirect signals

All of these come from reads we already have, at ~0 ms extra CPU (INFERRED unless marked):

1. **Own-action subtraction (side).** The agent logs every card it plays with time and tile. Any spell
   evidence without a matching own cast is the opponent's. This is the strongest single side rule.
2. **Tower HP drop signatures (planned).** Damage and `crown_tower_damage_percent` per spell are in
   `game_data.json` (VERIFIED, local: for example fireball 269 dmg, 23%; arrows 48 x 3 waves, 20%; rocket 580, 23%;
   zap 75, 25%; log 105, 13%; lightning 413, 25%; freeze 58, 26%). A step drop with no enemy unit in tower range
   is a spell. The size picks a short list (scaled by level). Arrows show 3 waves. Poison, Earthquake and Goblin
   Curse show a periodic tick (1/s).
3. **Group deaths in a radius.** Several of my tracks (or enemy tracks, for my own spells) ending within one or
   two reads, inside a circle of the spell's radius (VERIFIED radii, local `game_data.json`: Zap 2.5, Fireball 2.5,
   Arrows 3.5, Log 1.95 wide, Rocket 2.0, Poison 3.5, Earthquake 3.5, Freeze 3.0, Lightning 3.5, Tornado 5.5, Void 2.5,
   Goblin Curse 3.0). Swarms (skeletons, goblins, bats) dying together is a strong Zap, Log or Arrows cue.
   Limit: the BuildABot detector has no HP bars, so "many units losing HP" (not dying) is not observable today.
4. **Spawn-spell bodies.** Goblins appearing on my tower (Goblin Barrel); one barbarian in my half (Barbarian
   Barrel); royal_recruit (Royal Delivery); skeletons ringing a circle for 9 s (Graveyard); goblins appearing where my
   troops died (Goblin Curse). `opp_plays.py` already does part of this (`DEEP_CARDS`).
5. **Unit displacement.** Knockback from Fireball, Snowball and Log, or a pull toward a centre (Tornado): tracks
   jumping 1–3 tiles in one read against their walking direction. Cheap from the tracker. Noisy at 2 fps.
6. **Frozen units.** Freeze (4 s) and Vines stop units: tracks of several of my units standing still at once.
   A blue-tint test in each unit's box (hue shift versus the same track before) is a few ms of NumPy (INFERRED;
   KataCR models `freeze` as a unit state, VERIFIED).
7. **Elixir consistency.** The opponent elixir estimate exceeding 10 for long, or a sudden flood of enemy units
   it "cannot afford", hints at a missed spell. This is a soft prior, not a detector.
8. **Hand-cycle constraints.** Once 8 opponent cards are known, a spell event can only be one of their spells.
   Re-seen cards are bounded by the 4-card cycle (`REPLAY_S` logic).

Expected recall of signals 2–6 alone (INFERRED): good for spells that hit towers or kill groups; **blind to spells
that hit nothing visible** (a Log on an empty lane, Rage, Clone, Mirror, a missed Fireball). Most opponent spells are
cast *on* something, so the effect-based recall is still useful.

## Recommendation

| Rank | Approach | Recall / precision (INFERRED) | Effort | CPU per frame | Data / licence risk |
|---|---|---|---|---|---|
| **1 — build first** | **Event inference layer** from existing reads: own-action subtraction, tower-HP signatures, group-death-in-radius, spawn bodies, freeze stillness and tint, `giant_snowball` channel. Output `SpellEvent(spell candidates, t, xy, side, conf)` into `opp_plays.py` | Recall ~50–65% of opponent spell casts (most land on towers or groups); precision ~80–90% on side, lower on exact spell when damage is ambiguous | 2–3 days | ~0–3 ms | None: no new data or weights |
| **2** | **Own small spell detector**: spell-only classes (~15: fireball, arrows, rocket, log, zap, snowball, barbarian/goblin barrel, poison, earthquake, freeze, rage, graveyard, tornado, lightning, void, goblin-curse, vines, royal-delivery) plus a `spell-other` catch-all, on a low-res arena crop. Data: KataCR spell slices + our own cut-outs pasted on our own arena backgrounds, then fine-tuned on 300–800 hand-labelled frames from our recordings. Train on the 3080 Ti, export to ONNX. Use an Apache/MIT-licensed architecture (e.g. YOLOX-Nano or NanoDet) to avoid Ultralytics AGPL. Run at 4–8 fps on its own thread | Recall ~85–90% for area spells, Log and barrels; ~70% for Fireball, Arrows and Rocket in flight; Zap and Lightning low unless ≥8 fps; precision ~90% after temporal smoothing (≥2 hits) | 6–9 days (2 tooling, 2–3 labelling, 2 training and export, 1–2 integration) | ~15–30 ms at 288x448 on Mac CPU | Low if all data is our own frames plus MIT slices, kept private; Supercell IP caveat (§4) |
| **3 — tool, not product** | **SudhishNeel YOLOv8n as an offline pseudo-labeller** on our recorded frames, to pre-box spells for approach 2 (human confirms each). Load in an isolated venv with `torch.load(weights_only=True)` or convert first; it is a pickle | Spell AP unknown; zap, rocket and vines absent; no side | 1 day | Offline only | Licence "other" plus AGPL: never ship it or its outputs as a product; labels you confirmed by hand are your own work |

Not recommended: KataCR's YOLOv8-l ×2 at run time (too heavy for CPU, 2024 card set, AGPL code path), and Roboflow
sets (unverifiable licence, hand-card focus).

**Build first:** a one-hour frame check for Q3 (do opponent casts show a card-name caption or a team-coloured
ring?). Then the approach-1 event layer with its tests. Then collect labelled frames for approach 2 *during*
approach 1's validation, because it is the same labelling pass.

Wiring: spell events go to `ScreenOppPlays` as plays (spell card, cost) when side = enemy and confidence is above a
threshold. Low-confidence candidates only shrink the "unknown card" set and never charge elixir. In the policy board
tokens, add a short-lived `spell_area(spell, xy, radius, side, age)` token.

## Validation plan

1. **Record.** 10 ladder or friendly matches with `python -m pipeline.live.record --every 0.25` (4 fps; also
   tests whether 0.5 s loses short spells), with the agent's action log on. Keep everything local. Split **by
   match**: 6 dev, 4 held-out test.
2. **Label events, not boxes.** A small local tool (OpenCV window, keys for spell and side) steps through frames.
   One row per cast in `spell_events.csv`: `match, t_first_visible, spell, side, tile_x, tile_y, hit_something`.
   Own casts come from the action log for free, so a human labels only opponent spells: roughly 10–20 per match,
   about 15 min per match. Also mark cast-time cues seen (caption, clock, ring) to answer Q3 for certain.
3. **Match rule.** A predicted event matches a labelled one if the spell is the same (or in the candidate set, for
   approach 1), |Δt| ≤ 1.5 s and the distance is ≤ 3 tiles. Each label matches at most once.
4. **Metrics per spell and overall:** event recall, precision, side accuracy, top-1 spell accuracy, median latency
   (detection t − t_first_visible). Report recall separately for `hit_something = yes/no`.
5. **Downstream metric:** opponent elixir estimate error before and after, against a reconstructed truth (8
   known cards and labelled plays). Also the share of opponent spells the cycle tracker places correctly.
6. **Gates (proposed):** ship approach 1 into the elixir counter if precision ≥ 0.85 and side accuracy ≥ 0.95 on the
   held-out matches. Start approach 2 if recall on `hit_something = no` or short spells is < 0.5. Approach 2 ships
   when per-spell recall ≥ 0.8 for the 8 most common opponent spells at ≤ 30 ms per frame.
7. **Regression.** Freeze the 4 test matches' labels in the repo (CSV only, no frames committed) and add a
   pytest that replays saved per-frame reads (`Reads` pickles or JSON) through the event layer.

## Open questions

- Is there an opponent card-name caption or team-tinted spell area in normal ladder play? (§3; the one-hour frame
  check.)
- Can the recorder sustain 4–8 fps with all readers on? Scrcpy sends frames only on change, and our loop costs
  100 ms per frame today.
- Roboflow Universe licences and class lists: unread (403). A human must check them in a browser if anyone
  still wants them.

## Sources

- KataCR dataset: https://github.com/wty-yy/Clash-Royale-Detection-Dataset (README_en.md, `Clash Royale dataset annotation.md`, `Images annotate logs.md`, `version_info/annotation_v0.14.csv`, LICENSE, git tree via `api.github.com/repos/wty-yy/Clash-Royale-Detection-Dataset/git/trees/HEAD?recursive=1`)
- KataCR code: https://github.com/wty-yy/KataCR (README_en.md, LICENSE, `katacr/constants/label_list.py`, `katacr/build_dataset/generation_config.py`, `katacr/build_dataset/constant.py`, `katacr/yolov8/cfg.py`, `katacr/yolov8/ClashRoyale.yaml`)
- KataCR paper: https://arxiv.org/abs/2504.04783 (HTML v1)
- SudhishNeel model: https://huggingface.co/SudhishNeel/clash-royale-detector (README.md)
- SudhishNeel dataset: https://huggingface.co/datasets/SudhishNeel/clash-royale-detection (README.md, LABELLING.md)
- Pbatch: https://github.com/Pbatch/ClashRoyaleBuildABot ; https://huggingface.co/PBatch23888/clashroyale ; https://api.github.com/users/Pbatch/repos
- Local: `models/buildabot/src/clashroyalebuildabot/detectors/unit_detector.py` (`DETECTOR_UNITS`), `models/buildabot/src/clashroyalebuildabot/data/game_data.json`, `pipeline/live/opp_plays.py`
- Clash Royale wiki (MediaWiki API, wikitext): https://clashroyale.fandom.com/wiki/Fireball , /Rocket , /Arrows , /The_Log , /Poison , /Freeze , /Zap , /Lightning , /Earthquake , /Tornado , /Giant_Snowball , /Barbarian_Barrel , /Goblin_Barrel , /Graveyard , /Royal_Delivery , /Rage , /Clone , /Mirror , /Void , /Goblin_Curse , /Vines , /Category:Spell_Cards , /Basics_of_Battle , /Version_History
- Supercell Fan Content Policy: https://supercell.com/en/fan-content-policy/
- Supercell Terms of Service: https://supercell.com/en/terms-of-service/
- APK asset dump (not to be used): https://github.com/smlbiobot/cr-assets-png
- Other repos checked: https://github.com/bytelabs-oss/clash-jev , https://github.com/Jaasssoooonnnnn/FirstLight_CR , https://github.com/RoyaleGym/RoyaleGym , https://github.com/shawnxu0407/Clash_Royale_agent
- Roboflow Universe (search snippets only, pages 403): https://universe.roboflow.com/yolotrain-c7s7v/clash-royale-ut3g8 , https://universe.roboflow.com/sonixs-workspace/clash-royale-default-deck , https://universe.roboflow.com/school-d8ksc/clashroyale-wazgq
