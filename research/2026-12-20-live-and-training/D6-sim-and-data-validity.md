---
title: "D6 — RoyaleSim fidelity and IL_Replay_1115 validity for re-simulated imitation data"
date: 2026-12-20
status: draft
---

# D6 — Simulator fidelity and replay-data validity

Tags: **T1** = the system's own docs or code. **T2a** = a measurement (published, or my own read of a
sample). **T3** = opinion or inference. Every quote is copied from a page I fetched (listed under
Sources). No datasets or weights were downloaded. My only reads of dataset *rows* were the Hugging
Face dataset-viewer API (`/info` schema plus `/first-rows`: 100 action rows and 10 replay rows, 5 of
which parsed in full).

## Question

We plan to rebuild states by re-simulating `A1A2CV3/IL_Replay_1115` (actions only) in RoyaleSim 0.1.73
and RoyaleGym 0.1.38, using RoyaleImitate's `replays.py` approach, and then train a policy that will
later play the real game. How trustworthy is that? This file covers engine fidelity, dataset field
semantics, the RoyaleImitate replay path, version alignment, terms, and other datasets.

## 1. Engine fidelity

**Two published accuracy runs, on different engines. Neither scores held-out battles, crowns or final tower HP.**

- **Latest published figure (RoyaleGym site, royalesim 0.1.10, scored 2026-10-03).** T1/T2a. Position
  within ¼ tile with towers left out: **98.8%**. Hitpoints exact: **99.3%**. Scope: "73 recordings of
  40 matches". The caveats are the important part:
  - Card scope: "The recordings use 76 basic cards and one hero (the Hero Musketeer, played 3 times),
    and no champions or evolutions, so those aren't measured here."
  - In-sample only: "The numbers say how well the engine agrees with them, not how it does on battles
    it was never checked against. No figure for new battles is published yet."
  - Not reproducible: "The recordings of real matches are private, so the accuracy measurement is not
    something a reader can reproduce from a clone."
  - First-divergence causes in that run: attack timing 37.6% of misses, contact push 31.1%, walking
    30.4%, death 0.6%. 51 of 67 recordings never diverge.
- **Earlier run (RoyaleSim `docs/engine.md` and `docs/replay-parity.md`, client 16.402 corpus,
  Sept 2026).** T2a. No-tower position within ¼ tile was **56.5%** (49.4% before a spawner fix). Swarms
  were the weak spot. replay-parity.md states its own figures are superseded. In its words: "A
  **crowd** is not: five cheap swarm cards carry 63 % of the no-tower unit-ticks". So the jump to 98.8%
  happened between royalesim ~0.1.0 and 0.1.10, on the same private corpus.
- **No outcome-level metric is published.** I found no match rate for crowns, winner or final tower HP
  in any RoyaleSim or RoyaleGym doc. T1 (absence). The parity harness also feeds the engine more than
  our replays carry: "one deploy per group of a card's own units, at the tick they came to exist, plus
  the spell casts" (replay-parity.md §1). That is the *landing* tick, plus levels and tower HP.
- **Card coverage on the default table.** T1. "loads 143 of its 145 cards: the two it refuses are
  event cards, the Super Hog Rider and GlobalLightning" (engine.md). It also runs 63 evolved or hero
  forms and every champion's button. But many of those are table-read, not measured. mechanics.md
  repeats "read off its table, not measured" for most evolutions and heroes; for example, the Golden
  Knight's cooldown is "11,000 ms, a hypothesis, not measured". engine.md adds: "Some, such as the
  Mega Knight, carry a mechanic the engine does not read". Also: "Modelled, but not measured yet: most
  of how hiding buildings and status effects work (slow, freeze, damage over time…)".
- **Known divergences.** T1.
  - Tower targeting: "A tower with several units in range picks among them by a rule the engine does
    not yet reproduce" (replay-parity §6).
  - Seat asymmetry is copied from the game: "where a ground deploy is clamped, the point it lands on,
    and how the pathfinder breaks a tie" (engine.md).
  - One collision defect (summed push-outs).
  - 1 of 744 routes differs.
  - Rage and Heal scope are guesses (`spells.OWN_SIDE_AREA_SCOPE`).
- **Timing and elixir.** T1. "In the real game a play lands about 1.1 seconds (22 ticks) after the
  tap, and the card and the elixir only go when it lands." Command delay is optional and "The default
  is no delay". The match starts with 6 elixir ("because 6 is what the live game does"). The tick is
  50 ms (20 Hz), the same clock as the dataset.
- **Determinism.** T1/T2a. Integer-only engine with a per-tick board hash: "Two runs of one seed, plus
  a third resumed from a snapshot: 960 checks, none differ." The RoyaleGym FAQ is blunt: "Is it
  exactly like the real game? Close, but not exact."
- **The project's own judgement on sim-to-real.** T3 (their label). "Your bot learns the engine. It
  does not learn the game." They also say "If your deck uses champions, heroes or evolutions, treat
  what your bot learns about them as a guess until they are measured."

## 2. Dataset fields

### Coverage and anonymisation

From `manifest.json` and the README. T1.

- Size: 156,160 matches; 10,976,839 actions = 10,502,494 `play_card` + 474,345 `activate_ability`.
- Modes: Ranked 155,410 (Ultimate Champion 119,539, Royal Champion 35,506, Grand Champion 365);
  Grand Challenge 750.
- `dataset_id`: `royaleapi-20261115-final-v1`.
- Removed: player identifiers, raw replay IDs, URLs, absolute times, raw HTML, source hashes.
- The four `verification` checks (`anonymous_input_sha256`, `payload_identifier_scan`,
  `source_action_order_and_counts`, `all_parquet_row_groups_readback`) are all `passed`. These are
  integrity checks, **not simulation checks**.
- **No skip or validation rate against any engine is published.** The parent's `compatibility.json`
  reports only spot checks against *its own* FirstLight engine (156 equal conversions, 10 browser
  loads). The README also says: "Original random seeds, opening hands, card cycles and continuous
  battle states are absent."
- Every sampled payload carries `"audit": {"training_ready": false, …, "reconstruction_pending":
  ["original_seed"], "missing": ["battle_time"]}`. Duration comes from "end_time pixel position" with
  `native_finalization_equivalence: "unverified"`. T2a (5 payloads).

### The README's own adapter warning

T1, quoted. The README is written for **FirstLight** engines, not RoyaleSim:

- "Use `data_i` to map `team` and `opponent` to engine sides. Check coordinate conversion, source
  action order, the meaning of 20 Hz ticks, the timing of input submission and action execution"
- "Handle the card's deck form and its form at play separately."
- "Verify executed actions, the result, crown counts and final tower hit points before exporting a
  training cache."

### Field semantics a replayer needs

Schema from the viewer's `/info` (T1). Behaviour from my read of 5 parsed payloads and 100 action rows
(T2a, a tiny sample).

- **Join.** `actions` rows join `replays` on `replay_tag`. Order within a replay by
  `(replay_tick_20hz, source_index)`; RoyaleImitate sorts the same way. Put both perspectives of a
  battle in one split by grouping on `replay_tag`.
- **Ticks.** `replay_tick_20hz` is an integer on a 20 Hz clock; `time_seconds` = tick / 20. It comes
  from the RoyaleAPI HTML `data_t`. Whether it is the **tap** or the **landing** tick is not stated
  anywhere I found; the README tells adapters to check it. This is the open question that matters
  most, because the engine models a ~22-tick tap-to-land delay.
- **Coordinates.** Three frames are present:
  - `raw_royaleapi_units` / `raw_x,raw_y`
  - `native_world_units` / `native_x,native_y`: 1000 units per tile, arena 18,000 × 32,000
  - `grid_cell_floor` / `grid_x,grid_y`: floor of native / 1000

  Plus `subcell_offset_from_floor_center` and `inside_18x32_arena`. In the sample, the **native frame
  always has `team` at low y and `opponent` at high y.** Team median native_y is about 12.5–14.5k;
  opponent median is about 18.5–22.5k. The raw-to-native mapping depends on `data_i`:
  - `data_i=0`: native = (raw_x, 32000 − raw_y). Holds for every event in 4 replays.
  - `data_i=1`: native = (18000 − raw_x, raw_y). Holds for all 64 plays in 1 replay.

  `data_i` was constant within each replay. Each mapping is a single-axis reflection, not a
  half-turn, so one of the two `data_i` classes may come out **left-right mirrored** relative to the
  real screen (T3: this sample cannot tell which). Values like 8499 and 7501 sit ±1 unit off
  tile-centre.
- **Sides.** `side` ∈ {`team`, `opponent`}; `source_fields.data_s` is `t`/`o`. `requested_player_tag`
  is empty. Player labels reset per match.
- **Card keys and forms.**
  - Deck entries look like `{"card_key": "wall-breakers-ev1", "level": 16}`, with suffixes `-ev1` and
    `-hero`. 22 distinct evo or hero keys appeared in 5 replays (T2a).
  - Tower troop: `tower_card` (`tower-princess` in all 10 sampled sides).
  - `form_at_play` was `"unknown"` on **all 288** sampled plays (T2a). So the form at play is not
    recorded; it must be inferred from the engine's evolution cycle counter.
  - Final tower HP appears as `source_final_tower_hp {king, princess0, princess1, total}`, together
    with crowns and result.
- **Ability events.** `kind = activate_ability`: `card_key` and coordinates are null. In all sampled
  rows `ability_source_candidates` was `[]` and `ability_source_authoritative` was `false` (T2a). So
  **which hero or champion pressed is not given** and must be inferred from the deck.

## 3. RoyaleImitate replay path

Source: `royaleimitate/replays.py`, `tests/test_replays.py`, `replay_cards.json` at HEAD (version
0.2.18, MIT). T1 unless marked.

- **Targets the parent dataset.** `DATASET = "VanguardX101/IL_Replay"` is hard-coded. A local copy can
  be passed with `data_dir=` (it globs `replays/*.parquet`). The payload keys it reads are `battle.*.
  players[0].deck[].card_key`, `events[].{replay_tick_20hz, source_index, kind, side, card_key,
  coordinates.native_world_units}`. All of them are present in 1115 payloads (T2a).
- **Forms.** "A deck entry's card key loses its form suffix (`-ev1`, `-hero`)… Every card plays in its
  base form." `MatchSetup` gets only `decks` and `shuffle=NONE`, so it passes **no card levels, no
  tower troop and no forms** (code, `_replay`).
- **Deal.** It searches for an unshuffled order (a 4-card hand, then a queue) that explains every play.
  If none fits, the match is skipped as "no deal order fits the plays".
- **Time.** "A play recorded at tick `t` is made at the first decision at or after `t`. A seat makes
  one play per decision". The test confirms "A decision is ten ticks" (0.5 s), so plays are quantised
  late by 0–9 ticks. **No command delay by default**: "`make_env` has neither by default." With a
  delay and `hold_while_pending`, "a second play made before the first lands is refused and its match
  skipped."
- **Abilities.** "Ability presses are not replayed."
- **Coordinates to tiles.** `x = min(units_x * nx // (tiles_x*1000), nx-1)`, and likewise for y. Red
  (seat 1, `opponent`) gets the half-turn `x, y = nx-1-x, ny-1-y`: "Red acts in its own frame, turned
  half a turn". The test plays a native (8500, 26500) red play at its-own-frame tile (9, 5). `team`
  is always blue (seat 0) and **`data_i` is never read**. The code relies on `native_world_units`
  already being normalised.
- **Skip reasons:** `card not in the catalogue`, `not an eight-card deck`, `play of a card not in the
  deck`, `no deal order fits the plays`, `card not in hand`, `play refused by the engine`, and `not
  kept`. Each is counted into the shard manifest's `producer.skipped`.
- **The only skip numbers published.** RoyaleGym's "cloning a bot" page, run on VanguardX101/IL_Replay
  with default `make_env()` (engine version not stated). T2a: "1000 matches written (828570 rows);
  skipped: 181 play refused by the engine, 154 card not in the catalogue, 8 card not in hand, 3 not an
  eight-card deck". That is **346 / 1346 = 25.7% skipped**, which the page summarises as "about 1 in 4".
- **Card map gap.** T2a, my diff. `replay_cards.json` has 119 keys. The engine's 16.635 table names 26
  cards the map never targets, including **MinionGiant**, GiantBuffer, DarkMagic, MergeMaiden,
  GoblinRocketSilo, BarbarianLauncher, TriWizards and the event cards. A deck holding any of them is
  skipped as "card not in the catalogue". `minion-giant` already appears in my 5-replay sample.
- **Version pins.** `pyproject.toml`: `royalelearn>=0.5.16`, `royalegym>=0.1.0`, `numpy>=2.0`,
  `msgspec>=0.18`; the `[replays]` extra adds `huggingface_hub>=0.24` and `pyarrow>=15`. RoyaleGym
  0.1.38's `[all]` extra requires `royalesim>=0.1.71`, `royalelearn[torch]>=0.5.28` and
  `royaleimitate[replays]>=0.2.18`. All of these are floors, with no upper pins. The shard spec
  refuses rows replayed on another engine build: "Rows replayed on another engine are a different
  dataset, and the refusal is what stops that being silent."
- **Docs.** The spec says only that replaying recorded logs is out of its scope (§19.11): "Replaying
  recorded logs through the environment is out of scope here." `public-log.md` defines the
  command-delay convention for observation-only use: "Log each one at the tick it runs." That is, a
  log records *execution*, not tap, ticks.

## 4. Version alignment

- **The default card table matches the dataset's client exactly.** T1. "A battle runs the current
  client's card table, `cards-160635007-20261103.json` (the 16.635 client, from its game update of
  2026-11-03)". The table's provenance says "content 16.635.8 (the 2026-11-03 update)". The dataset
  says "client version code `160635007` and resource baseline `16.635.8-062a11e0`". Replays run Nov
  4–15, so they start the day after that update.
- **Other tables the engine ships.** T1. 16.402 (install-time, before 2026-10-06), a
  `client160402017_20261019` variant, 17.456 (`client_arms("17.456")`), and 17.456 Season 90 "from
  2026-12-07", updated by the 2026-12-10 content. None falls inside Nov 4–15, so there is probably no
  balance change inside the window. T3: this is inferred from the absence of a table, not from a patch
  log.
- **Remaining mismatch risks.**
  1. The engine's logic is calibrated mostly on 15.535.29 and 16.402 recordings. The 16.635 table
     supplies numbers, and engine.md says "Every number in this file is EVIDENCE, NOT SPEC".
  2. Table revisions within one client. The file version is `cards-160635007-20261103.3`, and the
     changelog shows 0.1.73 moving 39 ledger values "that recorded battles of client 16.635 read". So
     the **same replay can play differently across royalesim patch releases**. Pin the exact royalesim
     version and build digest.
  3. Levels. The dataset shows level-16 cards; RoyaleImitate passes none.
  4. Tower troops. The engine loads the Cannoneer, Dagger Duchess and Royal Chef "through
     `Battle.reset`", but RoyaleImitate passes no tower troop.
  5. The real game moves to 17.456 in December, so a policy trained on November / 16.635 data plays a
     different balance live.

## 5. Terms

- **Provenance.** T1. Every payload says `"origin": "RoyaleAPI"`. The audit names "frozen capture
  battle.html" and "every timeline data-t". The replays are **scraped RoyaleAPI replay-page HTML**, not
  the official Clash Royale API (which serves no replays). A sibling corpus (Cochon123) documents the
  same source: `https://royaleapi.com/data/replay?tag=...`.
- **Dataset licence.** T1. The card says `license: other`, `license_name:
  apache-2.0-original-contributions`. The LICENSE file is the plain Apache 2.0 text, with no added
  scope clause. The scope is stated only in the README: "The original documentation and licensable
  compilation work are available under Apache License 2.0." In the zh-CN README it is "原创说明文档和可授权的整理成果". So the
  licence covers the docs and the compilation. It **does not claim to license the underlying replay
  content** (game recordings, RoyaleAPI captures). It names no exclusion explicitly. The parent
  `VanguardX101/IL_Replay` card carries **no licence field at all**. The downstream
  `azygod/clash-royale-aligned-replays` calls 1115 "(Apache-2.0)", which overstates it. T3.
- **RoyaleAPI terms.** `royaleapi.com/terms` and `/tos` both returned **HTTP 403** to automated fetch.
  Not read, and I do not guess their content.
- **Clash Royale developer API terms.** `developer.clashroyale.com/#/terms` returned a 2.5 KB script
  shell with no terms text. Not read. It probably does not govern this data anyway (see provenance).
  T3.
- **Supercell Terms of Service (effective 2024-11-06).** T1.
  - Ownership of the data: the Service, "including … recordings of games played using a Supercell game
    client", is "owned by Supercell".
  - Playing with a bot: you may not "Use or take part (directly or indirectly) in the use of cheats,
    exploits, automation software, emulators, bots, hacks, mods or any unauthorized third-party
    software". Also no obtaining "any information from the Service … using any method not expressly
    permitted by Supercell."
  - Licence scope: "for your own non-commercial entertainment purposes."
- **Supercell Fan Content Policy (updated 2023-09-27).** T1. Fan content must not be content that
  "promotes or contains cheats, hacks, exploits, automation software, bots, mods or any unauthorized
  third-party software designed to modify or interfere with any Supercell game". It must also "Be
  non-commercial."
- **Reading.** T3, not legal advice. Training offline on the data is a grey area: Supercell owns
  recordings, and the dataset licenses only its compilation. **Deploying the trained policy in the
  real game is a direct ToS conflict** (the bots and automation clause), whatever the data source.
  RoyaleGym's own FAQ treats ladder-strength bots as "a cheating tool on Supercell's ladder". This is
  the operator's decision, but it is the one terms item that reads as a blocker rather than a risk.

## 6. Other datasets

- **`azygod/clash-royale-aligned-replays` (Apache-2.0 claimed).** T1. 1,920,703 "simulator-aligned"
  state-action transitions from **28,800** matches, built by "replaying all 32 shards of
  `A1A2CV3/IL_Replay_1115`" in "a C++17 headless simulator adapted from `itzik123/ClashRoyaleAi`". The
  states are therefore **re-simulated too**, by a weaker, unvalidated engine: "The C++ simulator is an
  approximation of Clash Royale mechanics." It uses an 18×34 grid. 28,800 / 156,160 = 18.4% of
  matches. Whether that reflects skips or subsampling is not stated (T2a/T3). Useful only as a
  comparison point.
- **`Cochon123/clash-royale-replays` (MIT claimed).** T1. 15,420 raw RoyaleAPI replay HTML captures,
  plus a cleaned subset of 1,592 battles. These hold **actions plus elixir tables** ("troop/spell/
  building/ability counts and leaked elixir per side") but no per-tick states. The same RoyaleAPI
  terms question applies.
- **`chrisrca/clash-royale-tv-replays` (MIT claimed).** Parquet by arena, tagged image/computer-vision
  (Clash Royale TV video-derived). I read only its metadata; its README fetch failed in my shell
  pipeline. Video frames are a different (vision) route, not engine states.
- **Bottom line.** T3. No public dataset gives **ground-truth per-tick states** at scale. RoyaleSim's
  own ground-truth recordings (RoyaleLive) are private: "Neither the recordings nor the clients' asset
  packs are distributed."

## Risks and what to measure ourselves

1. **Expected skip rate is about 25–40%, and it is not random.** T3, anchored on the published 25.7%
   for the parent set.
   - Catalogue skips rise for 1115, because new cards such as Minion Giant are unmapped.
   - "Refused play" skips remove fast-cycle and tight-elixir matches, which biases the corpus.
   - **Measure:** the full skip histogram on 1115 by reason, by league, and by archetype (deck
     clusters).
2. **Forms dropped.** The top ladder is evolution- and hero-heavy (22 form keys in 5 replays), and
   RoyaleImitate plays every card in base form. **Fix:** pass `forms=` to the engine's reset (the
   engine counts evolution cycles itself). **Measure:** outcome agreement with and without forms.
3. **Ability presses are dropped**, about 4.3% of events, and their source is unattributed. Champions
   and heroes then never use abilities, which skews elixir and fights.
4. **Tick semantics (tap vs land) and quantisation.** Plays are made 0–9 ticks late by the 10-tick
   decision, with no 22-tick command delay. If `data_t` is the tap tick, units land about 1.1 s early.
   **Measure:** replay a sample under delay 0 and delay 22, with ticks read as tap and as land, and
   pick the setting that maximises the match rate on final tower HP, crowns and winner.
5. **No outcome-level validation exists.** Compute it ourselves: per replay, compare engine crowns,
   winner and `source_final_tower_hp` with the recorded ones. Keep only replays within tolerance as the
   "trusted" training set, and report the rate. This is what the dataset README asks for.
6. **Lateral mirror by `data_i`.** Check whether `data_i=0` and `data_i=1` replays have consistent
   left/right lane statistics against the real client screen, for example from our own live captures.
   The engine is deliberately seat-asymmetric in three places.
7. **Levels and tower troops are not passed.** Pass per-card levels and `tower_card` if the
   `MatchSetup` API accepts them. Otherwise restrict to matches where both sides have equal levels and
   use `tower-princess`.
8. **Engine accuracy is in-sample and limited to basic cards.** Champions, evolutions and most heroes
   are unmeasured. Treat behaviours learned on them as weak, and weight training toward basic-card
   matches if transfer matters.
9. **Pin versions.** Rows are keyed to the engine build. royalesim patch releases change 16.635
   ledger values, so record the royalesim version and build digest in every shard. The live game moves
   to 17.456 in Dec 2026, so evaluate on the current table before playing live.
10. **Terms.** Deploying the policy in the live game breaches the Supercell ToS bots clause. The data
    licence covers only the compilation. The RoyaleAPI terms are unread (403).

## Sources

All fetched 2026-12-20.

- HF API, IL_Replay_1115: https://huggingface.co/api/datasets/A1A2CV3/IL_Replay_1115
- IL_Replay_1115 README: https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/resolve/main/README.md
- IL_Replay_1115 README.zh-CN.md: https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/resolve/main/README.zh-CN.md
- IL_Replay_1115 manifest.json: https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/resolve/main/manifest.json
- IL_Replay_1115 LICENSE: https://huggingface.co/datasets/A1A2CV3/IL_Replay_1115/resolve/main/LICENSE
- Dataset viewer schema: https://datasets-server.huggingface.co/info?dataset=A1A2CV3/IL_Replay_1115
- Dataset viewer sample rows (actions and replays configs): https://datasets-server.huggingface.co/first-rows?dataset=A1A2CV3/IL_Replay_1115&config=actions&split=train
- Parent dataset VanguardX101/IL_Replay: README, manifest.json, compatibility.json under https://huggingface.co/datasets/VanguardX101/IL_Replay
- RoyaleImitate (gh api, HEAD): `royaleimitate/replays.py`, `royaleimitate/replay_cards.json`, `tests/test_replays.py`, `pyproject.toml`, `README.md`, `CHANGELOG.md`, `docs/spec.md`, `docs/guide.md`, `docs/public-log.md`, `docs/alarms.md` — https://github.com/RoyaleGym/RoyaleImitate
- RoyaleSim (gh api, HEAD): `README.md`, `LICENSE`, `CHANGELOG.md`, `docs/engine.md`, `docs/replay-parity.md`, `docs/card-coverage-queue.md`, `docs/mechanics.md`, `data/client_additions/minion_giant.toml`, `data/raw/retroroyale-2018/README.md`, `data/derived/cards-160635007-20261103.json` (header and card names) — https://github.com/RoyaleGym/RoyaleSim
- RoyaleGym site sources (gh api): `docs/site/pages/accuracy.md`, `faq.md`, `clash-royale/cloning-a-bot.md`, `clash-royale/configuration-objects/action-parsers.md` — https://github.com/RoyaleGym/RoyaleGym (rendered at https://royalegym.github.io/RoyaleGym/)
- PyPI JSON: https://pypi.org/pypi/royalesim/json , https://pypi.org/pypi/royalegym/json
- Supercell Terms of Service: https://supercell.com/en/terms-of-service/
- Supercell Fan Content Policy: https://supercell.com/en/fan-content-policy/
- RoyaleAPI terms: https://royaleapi.com/terms and https://royaleapi.com/tos — **HTTP 403, not read**
- Clash Royale developer API terms: https://developer.clashroyale.com/#/terms — script shell only, not read
- Other datasets: https://huggingface.co/datasets/azygod/clash-royale-aligned-replays , https://huggingface.co/datasets/Cochon123/clash-royale-replays , HF API metadata for chrisrca/clash-royale-tv-replays
