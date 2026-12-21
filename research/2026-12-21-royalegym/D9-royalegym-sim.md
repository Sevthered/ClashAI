---
title: "D9 — RoyaleGym / RoyaleSim as the simulation foundation: fidelity, versions, unused features"
date: 2026-12-21
status: draft
---

# D9 — RoyaleGym / RoyaleSim as the simulation foundation

Tags: **VERIFIED** means I read it at the source: installed package code, a GitHub file or the API, or
PyPI JSON. **INFERRED** means my own reasoning, not stated at a source. This builds on
`research/2026-12-20-live-and-training/D6-sim-and-data-validity.md` (D6) and does not repeat it.
I downloaded no dataset and no weights, and I uploaded nothing. There was one local read-only check:
I read the `payload_json` column of 2 of the 32 local `data/il_replay_1115/replays` shards (10,000
matches) to find out which card keys cause the catalogue skip. I report only aggregate counts.

## Summary

- **We already run the latest release of every package.** royalesim 0.1.73 (2026-12-18), royalegym
  0.1.38 (2026-12-17), royaleimitate 0.2.18 (2026-12-02) and royalelearn 0.5.28 (2026-12-11) are the
  newest on PyPI. Only RoyaleGym has newer code: 4 unreleased commits, docs plus a state-reader
  protocol. There is nothing to upgrade the venv to. VERIFIED.
- **The repo's *pinned* runtimes are the old part.** The default pin is royalesim 0.1.13 with
  royalegym 0.1.15 (2026-10-05). `20261006` is 0.1.17 with 0.1.18. Both are about 60 engine releases
  behind. They predate the 16.635 default card table (0.1.65), tower troops (0.1.61) and the removal
  of the older clients' mechanics (0.1.62). `unpinned-linux` runs 0.1.73 with **no byte check**.
  VERIFIED (`pipeline/royale_runtime.py`, build manifests).
- **The 16% "card not in catalogue" skip is a gap in RoyaleImitate's card-key map, not in the
  engine.** In the 10,000 matches I read, 16.4% were skipped. They involve four keys: `minion-giant`
  (1,057 matches), `spirit-empress` (368), `void` (172) and `rune-giant` (99). Engine 0.1.73 has all
  four cards, as `MinionGiant`, `MergeMaiden`, `DarkMagic` and `GiantBuffer`. Adding four map entries
  recovers them, but the engine has not measured those cards. VERIFIED.
- **The 12% tower-troop skip is our own rule.** Engine 0.1.61+ accepts
  `Battle.reset(..., tower_troops=[blue, red])` with `ChefTower`, `Cannoneer` or `DaggerDuchess`.
  RoyaleGym 0.1.38 does not pass that argument through. Our `royale_env.set_tower_troops` call
  exists only on the ClashBot fork runtime. VERIFIED.
- **No published number can predict outcome agreement.** The only parity figure (98.8% of
  unit-ticks within ¼ tile) is in-sample, comes from private recordings and royalesim 0.1.10, and
  covers 76 basic cards plus one hero. The engine was checked on 18 "thin slice" cards. Our ~57%
  crown agreement is the first outcome-level number we have. The likely causes are ability presses
  that are not replayed, unknown tap-vs-land tick semantics with no command delay, the evolution-,
  hero- and champion-heavy top-ladder decks, and divergence that compounds over a match. Matches
  "ending early" follow from that divergence: when crowns differ at 3:00, there is no overtime.
  INFERRED from VERIFIED parts.
- **Unused features worth having:** six scripted opponents (`royalegym.opponents.ladder()`), a
  seat-balanced evaluator with Wilson intervals, and a PFSP opponent pool. RoyaleLearn adds a whole
  league stack: Wilson gate, Bradley-Terry rater, matchmaker, eval farm and worker processes. There
  are also a vectorised self-play env, curriculum start states, `client="17.456"` for the live
  balance, trace verify and render, and `PublicLogMemory` for the public observation fields with no
  engine at all. VERIFIED.
- **The main alternative is crforge** (voonhous, Apache-2.0, Java). It claims tick-exact
  reproduction of 100% of real 17.456 coverage battles and about 127k steps/s. RoyaleSim already
  ports parts of it. It needs game tables built on your machine from the game's own files, which is a
  constraint question for the operator. VERIFIED claims, not checked by us.
- **Recommendation:** stay on 0.1.73 and promote it to a reviewed pin. Fix the two skips and the
  ability presses on our side. Send the card map and the `tower_troops` pass-through upstream, after
  asking. Run the held-out fidelity check below, and use it as a gate on every engine bump.

## 1. What the packages are

| Package | Repo | Licence | What it is | Latest on PyPI (date) | Ours |
|---|---|---|---|---|---|
| royalesim | github.com/RoyaleGym/RoyaleSim | MIT AND Apache-2.0 (PyPI); GitHub API says NOASSERTION | Rust battle engine with a PyO3 binding (abi3 wheel). Integer-only, 50 ms tick, 18,000 units per tile | 0.1.73 (2026-12-18) | 0.1.73 |
| royalegym | github.com/RoyaleGym/RoyaleGym | MIT | Gymnasium and PettingZoo envs, observations, masks, rewards, opponents, eval | 0.1.38 (2026-12-17) | 0.1.38 |
| royalelearn | github.com/RoyaleGym/RoyaleLearn | MIT | Self-play PPO harness: rollout farm, ladder, gates, metrics | 0.5.28 (2026-12-11) | 0.5.28 |
| royaleimitate | github.com/RoyaleGym/RoyaleImitate | MIT | Imitation add-on for RoyaleLearn: shards, BC, `demo_bc` and `reference_kl` regularisers, replay import | 0.2.18 (2026-12-02) | 0.2.18 |
| royaleviser | github.com/RoyaleGym/RoyaleViser | MIT | Live and saved battle viewer | 0.1.2 (2026-10-05) | not installed |

All VERIFIED (PyPI JSON, `gh api orgs/RoyaleGym/repos`, installed `METADATA`).

- **Who.** GitHub organisation `RoyaleGym`. RoyaleSim commits: JinxTheCatto 1,989, jin-wind 2,
  Kazox61 1. In effect it is a one-maintainer project, with outside PRs merged by hand (issues #2–#5).
  VERIFIED. Our own `royale_env.py` docstring calls it "the owner's friend's Rust engine".
- **How it is built.** A Rust core (`crates/royalesim`) is exposed to Python. Card tables are
  **decoded from Supercell client files**. The 16.635 table's provenance reads "Supercell csv_logic/ of
  the 160635007 client … decoded by tools/decode_sc_assets.py". A 2018 table is vendored "from a
  public archive", and "All content and trademarks are Supercell's … not covered by this repository's
  MIT licence". Code ported from crforge keeps Apache-2.0 (`THIRD_PARTY_NOTICES.md`). Mechanics are
  calibrated against private recordings: 737 of 863 ledger keys are `measured`, and the rest are
  guess, hypothesis or community (`docs/calibration.md`). VERIFIED.
- **Client and table version.** The default is client 16.635 (`cards-160635007-20261103.3`, content
  16.635.8, 2026-11-03). That is the same client as IL_Replay_1115 (D6).
  `royalesim.client_arms("16.635")` returns `{}`, because the shipped ledger *is* 16.635. The other
  options are `client_arms("17.456")` (47 overrides) and `"17.456-20261207"` (the Season 90 table).
  `"16.402"` and `"15.535"` raise "its own mechanics were removed in RoyaleSim 0.1.62". VERIFIED by
  running the installed 0.1.73.
- **Release cadence.** royalesim had 64 releases between 2026-10-04 and 2026-12-18, about one a day,
  often several in one day. royalegym had 27, royalelearn 24 and royaleimitate 12. GitHub Releases
  for royalesim v0.1.72 and v0.1.73 have **empty bodies**, so `CHANGELOG.md` is the record. VERIFIED.
- **Sibling: RoyaleBot** (MIT) "Play the bot you made with RoyaleGym in Nulls Royale". That is a
  private server, so it is **out of scope under our constraints**. Listed here only so nobody adopts
  it by accident. VERIFIED that it exists.

## 2. Fidelity

### Published numbers

| Figure | Method | Data | In-sample? | Source |
|---|---|---|---|---|
| 98.8% of unit-ticks within ¼ tile, 99.3% HP exact (towers excluded); 99.5% and 98.8% with towers | replay recorded plays, compare every unit every tick | 73 recordings of 40 matches, 602,830 unit-ticks; 76 basic cards plus Hero Musketeer; **no champions, no evolutions**; royalesim 0.1.10, 2026-10-03 | **Yes**: "the recordings every change to the engine has been checked against for weeks". Private, so not reproducible | RoyaleGym `accuracy.md`, VERIFIED |
| 56.5% / 79.5% (towers excluded) | same | 2026-09-22/23 run; only 270,972 unit-ticks, because 40 recordings stopped at an unsupported card | Yes | same page; D6 |
| Knight 97.9%, Goblins 99.5%, Skeletons 98.6% within ¼ tile | same run as 98.8% | — | Yes | VERIFIED |
| 743 of 744 routes node for node; 99.24% of per-tick contact positions exact over 31 captures | mechanism tests | private captures | Yes | `engine.md`, VERIFIED |
| Command delay: a tap runs 1072–1099 ms later (21–22 ticks) | live client, device clock | — | — | `mechanics.md`, VERIFIED |

**No outcome-level figure (winner, crowns, final tower HP) is published anywhere, and neither is any
held-out figure.** VERIFIED as an absence in `accuracy.md`, `engine.md` and `replay-parity.md`.

### Known limits (VERIFIED unless marked)

- **Card scope.** "The 18 cards in the card table's `thin_slice` are the ones the engine has been
  checked on". The thin slice is Knight, Archer, Musketeer, Giant, HogRider, Minions, BabyDragon,
  Valkyrie, SkeletonArmy, Cannon, Tesla, Fireball, Zap, Arrows, Log, Prince, Wizard and GoblinBarrel.
  "Some, such as the Mega Knight, carry a mechanic the engine does not read." 143 of 145 cards load.
- **Evolutions, heroes, champions.** 63 forms load. "What each form does was measured on client
  15.535.29 where the tests say so; the rest are named constants." The champion charge "comes back
  11 seconds after his dashes end, a figure not measured yet." Mirror Evolution is "read off the
  table, not measured."
- **Tower troops.** `tower_troops` came from outside PRs #2 and #4 in 0.1.61. I found no
  measurement of Royal Chef, Cannoneer or Dagger Duchess behaviour. INFERRED: treat them as unmeasured.
- **Overtime and tiebreak.** 120 s sudden-death overtime "measured by a third party". Triple elixir
  in its last 60 s. The post-overtime tiebreak is "community-sourced (`lowest_tower_hp_absolute`)".
  King activation is 3,550 ms (measured).
- **Targeting and pathing.** Tower target choice among several units "the engine does not yet
  reproduce" (D6). One route in 744 differs. There is one collision defect (summed push-outs). The
  collision push model, separation iterations and `DAMAGE_ARITHMETIC` are `guess, LOW`. The arena
  tilemap is the "~2018 tilemap, datamined MEDIUM".
- **Status and hiding.** 13 of the 26 `status.*` keys and 5 of the 7 `hide.*` keys are community,
  hypothesis or guess. 5 of the 17 Rune Giant `enchant` keys are hypotheses.
- **Placement.** Open issue #7: the Log is refused on the river of a lane whose enemy Princess Tower
  is down. The live game allows it, so a replayed Log there fails as "play refused".
- **Deploy delay.** The command delay defaults to **0**. The live tap-to-land delay is about 22 ticks.
- **Elixir.** The match starts at 6 ("because 6 is what the live game does", D6). Regen doubles and
  triples on the documented clock. `MANA_ON_DEATH_FOR_OPPONENT_UNIT` and the starting-hand rule are
  `guess/community`.
- **Levels.** Issue #6 reported stats above level 11 as 0.8% low at level 16. The maintainer closed
  it: "The engine takes each level's multiplier straight from the client's own table." So this is not
  a known bug.
- **Project's own position.** "Your bot learns the engine. It does not learn the game." Also: "If your
  deck uses champions, heroes or evolutions, treat what your bot learns about them as a guess."

### Which of our mismatches this explains

| Our measurement | Explanation | Status |
|---|---|---|
| 16% skipped, "card not in catalogue" | `royaleimitate/replay_cards.json` has 119 keys and lacks `minion-giant`, `spirit-empress`, `void` and `rune-giant`. In 2 shards (10,000 matches): 1,636 skipped = 16.4%, made up of 1,057, 368, 172 and 99 matches. The engine has all four cards. Void = `DarkMagic` (RoyaleSim `tests/dark_magic.rs`: "THE VOID (DarkMagic)"); Rune Giant = `GiantBuffer` (`tests/enchant_claim.rs`); Spirit Empress = `MergeMaiden`, a variant card (`src/py.rs`). | VERIFIED |
| 12% skipped, non-Princess tower troop | Our rule (`replay_resim.py`: "the stock engine only fields the Princess"), which is out of date on 0.1.73. In the sample, sides carry royal-chef 5.2%, dagger-duchess 2.1% and cannoneer 0.8%. | VERIFIED |
| ~57% crown agreement, ~900 tower-HP MAE | Several causes, none of them quantified upstream. (a) Ability presses are not replayed: 4.3% of dataset actions (D6), so champions and heroes never use their buttons. (b) Command delay is 0 and `tick_offset` is 0, while the dataset tick may be the tap: a 22-tick question. (c) Most top-ladder cards, forms and champions are outside the measured set. (d) The 98.8% per-tick figure is in-sample and given *landing* ticks. Small per-tick errors compound into different fights and different towers. (e) Elixir drift: our 40-tick `elixir_slack` retry shifts plays late. (f) No seed or opening hand: the deal is inferred. (g) Open placement and targeting gaps, such as issue #7 and tower target choice. Our own earlier ablation (forms base → deck: 55.0% → 56.8%, MAE 1031 → 941, n=400) shows that forms matter but are not the main factor. | INFERRED (causes VERIFIED to exist) |
| About half of matches end early in the sim | This follows from the divergence. If the sim's crowns differ at 3:00, the match ends with no overtime. A sim 3-crown also ends it. RoyaleSim's rules here (120 s overtime, tiebreak) are documented. The early end is not a separate engine bug. | INFERRED |
| Start elixir 6.0; regen 2.81 / 1.40 / 0.93 s | This is the engine's documented model (6 "is what the live game does"). I found no source that disputes it. | VERIFIED as the engine's claim |

Two more things to check. INFERRED: the 16.635 table lists `DarkMagic` (Void) at **5** elixir. My
memory of the live card is 3 elixir. Check this before trusting Void matches, because a wrong cost
would turn into elixir refusals. `MergeMaiden` (Spirit Empress) is a variant card with
`MergeMaiden_Normal` and `MergeMaiden_Mounted` forms at 6 elixir, so the map entry may need a form or
cost rule.

## 3. Changes between versions

**Venv versus latest:** there is no difference. Each tag compared with HEAD: RoyaleSim, RoyaleLearn
and RoyaleImitate are 0 commits ahead. RoyaleGym is 4 ahead (VERIFIED):

- `protocol.UNREAD_FIELDS_KEY`, `UNREAD_FIELDS_BY_KEY`, `check_unread_fields()` and `NOT_SAID`. These
  let a program that builds states itself, "such as a reader of a running game", declare fields it
  does not read. **This is relevant to our live bridge.** Adopt it when it is released.
- Docs and test housekeeping for 0.1.72 and 0.1.73.

**Pinned runtime (0.1.13–0.1.17) versus 0.1.73**, the changes that affect us (VERIFIED, from the
CHANGELOGs):

| Version | Change | Effect on us |
|---|---|---|
| royalesim 0.1.61 | `reset(tower_troops=, king_levels=)`; Mirror Evolution; `state_json(extra=True)` exposes the draw queue and hand forms | Tower troops become possible; saves on the 16.635 table made by older builds are refused |
| 0.1.62 | "The engine models one client, 16.635." The 15.535 and 16.402 mechanics are removed and selecting them raises. "Battles and banks saved by earlier versions no longer load." | **API break**; old snapshot banks are dead |
| 0.1.63 | `match.DELAYED_PLAY_HAND = client16635_cycles_at_touch` (with a delay, the card leaves the hand at the touch) | Matters if we turn the command delay on |
| 0.1.64 / 0.1.65 | **Default card table becomes 16.635.** The catalogue drops to 143 cards, so the default obs vector goes from 1783 to 1759 numbers, and `card_ids`/`unit_ids` pins are refused. Elixir Collector pays every 15 s, not 13. `set_command_delay_ticks` applies to the running battle. Adds the 17.456 table as an option | **Obs shape and checkpoint break** for anything built on the old default |
| 0.1.68–0.1.72 | 17.456 and Season 90 tables, with dozens of 17.456 arms as options. The 16.635 default "does not move" in most of these | Lets us evaluate on the live balance |
| 0.1.73 | **39 ledger values move to what 16.635 recordings show, plus 96 new arms measured on 16.635 battles**: post-kill wait, chase drop range, hook drag, Monk deflect, centre-lane frame, doomed-target test, and more. `state_json(extra=True)` gains 47 unit columns. A RoyaleGym that lacks the new columns refuses 0.1.73 | **Battles on the default table play differently from 0.1.72.** Records must carry the royalesim version (D6 point 9) |
| royalegym 0.1.32 | A plain `RustEngine` moves an out-of-territory troop tap to the nearest legal tile (GYM_ARMS) | Mask and placement behaviour changed |
| royalegym 0.1.38 | Needs royalesim ≥0.1.71; `set_state_extras()` for the whole export | — |

Coverage: the engine now has every card in the 1115 decks I sampled. The gaps sit in the RoyaleImitate
map and in our tower-troop rule.

## 4. Features we do not use

All VERIFIED in the installed source unless marked.

- **Scripted opponents** (`royalegym/opponents.py`): `ladder()` returns noop, random (0.7),
  first-affordable, defend, push and patient(ready=3). They read only the action mask, so they are
  colour-safe and stable across observation changes. Caveat: the round robin in the docstring was
  measured **on MockEngine**, not on RustEngine, and the large seat gaps (+12–13.5%) are unexplained.
  Re-measure on 0.1.73 before using it as a strength scale. **This fills our "no scripted opponent"
  gap for the eval panel and for league anchors.**
- **Evaluation** (`royalegym/evaluate.py`): `evaluate()` plays every pairing on both seats, reports the
  seat halves separately, and gives Wilson intervals. RoyaleLearn adds
  `royalelearn.ladder.evaluate.EvalRunner` (fixed seed sets, bootstrap and paired intervals) and
  `EvalFarm` (eval battles in worker processes).
- **League and self-play:** `royalegym.selfplay.OpponentPool` (uniform, latest or PFSP sampling, plus
  Elo). `royalelearn.ladder`: `LadderPool` (registry, result log, snapshot archive, champion chain),
  `MixMatchmaker` (mirror, pool or scripted role per slot, PFSP shaping), and `WilsonGate` (a
  candidate must have a 95% Wilson lower bound > 0.52 over 1,000 paired battles, which is about
  55.2% observed). It also has `BradleyTerryDavidsonRater` for decisions, with Elo for display only,
  and eviction. **This is close to the RL league we plan, and already built.**
- **Vectorised and batched envs:** `ClashSelfPlayVecEnv` (N games as 2N agent slots, same-step
  autoreset, addressable seeds through `autoreset_seed_fn`), `make_gym_vec_env`, PettingZoo
  `ClashParallelEnv`. RoyaleLearn has a rollout worker farm with batched inference, and scripted seats
  played inside the worker at about 5 µs each.
- **Determinism:** the engine is integer-only and keeps a per-tick `state_hash`. `save`/`load`
  snapshots exist. `royalelearn.determinism` defines three tiers (T1 env-exact is unconditional).
- **Curriculum and start states** (`state_mutator.py`): `MidGameStateMutator`,
  `ScriptedBoardStateMutator`, `SnapshotStateMutator`, `DeckCurriculumStateMutator`,
  `WeightedStateMutator`. INFERRED use: start RL episodes from early-match states of re-simulated
  replays, which is where the sim agrees best with the real match.
- **Client choice:** `make_env(client="17.456")` or `client_arms("17.456-20261207")` plays the Season 90
  table. The live game moved to 17.456 in December (D6). Run evaluation on it before playing live.
- **Traces and rendering:** `royalegym.replay` (record, `verify_trace` re-simulates and checks hash by
  hash), `royalegym.render` (a self-contained HTML viewer), RoyaleViser (live).
- **Observations:** `SpatialObsBuilder` and `EntityListObsBuilder`, fair-information `MatchMemory`
  (opponent elixir counted from seen plays), `Reveal`, unit buffs and identity planes. `landing.py`
  gives the actual landing tile against the tap (buildings get relocated).
- **Rewards** (`reward.py`): WinLoss, Crown, TowerHP, ElixirTrade, ElixirLeak, PlacementDepth,
  IllegalAction, and `CombinedReward`. Done conditions keep termination and truncation separate.
- **RoyaleImitate:** `cloning.record`/`clone`, `demo_bc` (BC on demonstrations during PPO),
  `reference_kl` toward a snapshot or the champion, `warm_start`, and `split.is_validation` (a
  group-hash split, default 5%). `public_log.PublicLogMemory` rebuilds the fair observation fields
  (both elixir bars, own hand and cycle, cards seen, time since the last play) **from a play log with
  no engine**. INFERRED use: features for all IL_Replay matches, including the skipped ones, and a
  cross-check for our live screen readers.
- **Engine extras:** `set_command_delay_ticks`, `check_deploy`, `state_json(extra=True)`,
  `progress_json`, `rng_stream`, `tower_troops()` and `king_levels()` readback.

## 5. Throughput

Published figures (VERIFIED). All of them **predate the current engine**, as `performance.md` says
itself:

- Engine only, 2026-09-13: 58k–112k ticks/s single core for scripted battles. Brawls run at
  16k–51k ticks/s depending on the pathfinder. Save or load takes about 140–150 µs.
- Through Python, 2026-09-21: 55k–63k ticks/s, so a 3-minute match is about 60 ms.
- `env.step()` with observations and mask: about 890–1,012 steps/s. "The Python observation builder
  is the bottleneck, not the engine."
- RoyaleLearn, 2026-09-23, real engine: **one eval battle takes 8.02 s network against network and
  0.195 s scripted against scripted.**

Ours: 0.07 s per replay re-simulation, which is about 3,600–6,000 ticks, or roughly 50k–85k ticks/s
including our frame recording. That matches the published figure. Our 13 s per policy-vs-policy
match is about 1.6× RoyaleLearn's 8.02 s, so the cost is inference plus Python observations, not the
engine. INFERRED fixes: batch both seats and N games through `ClashSelfPlayVecEnv`, use RoyaleLearn's
worker farm for evaluation, and use scripted anchors at 0.2 s per match.

## 6. Alternatives

| Engine | Licence | Language | Fidelity claim | Notes |
|---|---|---|---|---|
| **crforge** (voonhous/crforge) | Apache-2.0 | Java 21, plus Python env | "Tick-exact … with no tolerance" on recorded battles. Coverage badges: **100.0%** of battles reproduced to the end on data versions 17.456.261212 and 261213. Coverage sets of tens of thousands of battles per version (20,763 for 16.635.8). About 127k steps/s single thread | **The tables are not shipped.** "The build makes them on your machine from the game's own files." The reference traces include per-tick RNG state from the game. Our repo already has a seam (`ROYALE_ENGINE=crforge`, `pipeline/crforge_core.py`, pin `ad8ef3a`). RoyaleSim ports code from it. 78 stars. Claims VERIFIED as stated, not checked by us |
| itzik123/ClashRoyaleAi | MIT | C++ with Python bindings | 132 cards, 41 evolutions, **10 ticks/s** clock, about 10 ms per match. An approximation with no parity figure | The source of the azygod "aligned replays" (D6) |
| Sterling-Wong/CR-online-benchmark | Apache-2.0 | — | A benchmark built on crforge: public bot protocol, versioned results | An idea for an external eval panel |

Server emulators (retroroyale and similar) and screen bots (py-clash-bot) are not simulators. The
server emulators are also out of scope under our constraints.

Even crforge cannot be tick-exact on IL_Replay, because the dataset has no seeds, no opening hands
and no tap/land semantics. Some outcome error is irreducible whichever engine we use. INFERRED.

## Recommendation

1. **Stay on the venv versions** (0.1.73 / 0.1.38 / 0.2.18 / 0.5.28). There is nothing newer. **Make
   0.1.73 a reviewed pin.** Write a build manifest with byte hashes for it, as for `fin16-linux`, so
   that `unpinned-linux` stops being "no byte check". Record `Battle.provenance()`
   (`bc7215b…`, clean) and the card-table FNV in every corpus record and checkpoint. Expected risk if
   anything still trains on the old pins (0.1.13–0.1.17): obs vectors change size, checkpoint stamps
   differ (`require_same` refuses a resume, so start a new run from the checkpoint as init), snapshot
   banks are refused, and tests that pin state hashes or the 145-card catalogue fail. Re-baseline the
   tests rather than forking them. Do not move to `client="17.456"` for training yet, because the
   corpus is 16.635. Use it for an "as live" evaluation column.
2. **Fix on our side first.** These are cheap, and each is measurable with the plan below:
   - add the four card keys (`minion-giant` → `MinionGiant`, `void` → `DarkMagic`, `rune-giant` →
     `GiantBuffer`, `spirit-empress` → `MergeMaiden`, after checking cost and variant). Expected
     **+16% of matches** replayable, in a separate "unmeasured cards" stratum;
   - pass tower troops through `Battle.reset(tower_troops=...)`. RoyaleGym does not forward it, so this
     needs a small wrapper or an upstream PR, and it replaces the fork-only `set_tower_troops`.
     Expected **+12% of matches**, in an "unmeasured tower troop" stratum;
   - replay ability presses where the side has exactly one button carrier, so attribution is
     unambiguous;
   - sweep `tick_offset` / `set_command_delay_ticks` ∈ {0, 22} on a dev split, as D6 point 4 asked.
3. **Contribute upstream, after asking:** posting to GitHub is an outward-facing act. Candidates: the
   four RoyaleImitate map keys; `MatchSetup.tower_troops`/`king_levels` forwarding in RoyaleGym; a
   test or report for the `DarkMagic` cost if it proves wrong; and possibly our outcome-agreement
   aggregates. That would be the first held-out outcome number for the engine, as counts only, never
   data.
4. **Build our own fidelity check** (below), and run it as a gate on every engine bump. It is the
   only outcome-level number anyone has for this engine.
5. **crforge is an operator decision, not mine.** Its claimed fidelity and speed are better. But using
   it means building tables from game client files on our machine, which sits close to our "no
   reverse engineering of the official client" line. RoyaleSim does the same decoding upstream and
   ships the result.

## Fidelity-measurement plan

Goal: one reproducible outcome-level score per (royalesim version, pipeline settings), on matches
never used for tuning.

**Split.** Split by `replay_tag`, so both perspectives of a battle stay in one split. Use
`sha256(replay_tag) % 100`: buckets 0–4 are the **held-out test** split (about 7,800 matches),
buckets 5–9 are **dev** (used to tune `tick_offset`, delay and `elixir_slack`), and the rest are
training. Freeze the tag lists in a file and never re-draw them. Bucket by tag string, so that
RoyaleImitate's integer-group `is_validation` does not drift.

**Sample.** For gating, use a fixed 2,000-match subset of the test split. A 57% rate then has a 95%
CI of about ±2.2 pp. At 0.07 s per match that is about 2.5 minutes on one core. Run the full test
split for releases.

**Metrics per run**, overall and per stratum:

1. Replay rate, with a skip histogram by reason (catalogue, tower, deal, card not in hand, refused
   code N).
2. Completion rate (`plays_not_replayed == 0`), and the median fraction of plays replayed.
3. Winner agreement (win, loss or draw), with a Wilson CI.
4. Exact crowns agreement per side (the current `crowns_same`).
5. Final tower-HP MAE per tower, raw and as a % of that tower's max HP at its level. Compare the
   princess pair sorted, as now.
6. Elixir refusals: the share of plays that needed a retry, and the mean retry delay in ticks.
7. Baselines for scale: majority-class winner and constant-crowns predictors on the same matches.

**Strata:** basic cards only (thin slice), or not; any evolution, hero or champion; ability presses
in the match; tower troop; the four newly mapped cards; league; `data_i`; match length (regular time
against overtime).

**Proposed acceptance thresholds.** These are my judgement, set as targets, not facts:

- Skip rate ≤ 10% after the map and tower fixes.
- On replayed matches: winner agreement ≥ 75%, exact crowns ≥ 65%, tower-HP MAE ≤ 600, completion
  ≥ 70%.
- On the basic-card stratum: winner ≥ 85%.
- **Regression gate:** an engine or pipeline change may not lower winner agreement or exact crowns
  by more than 2 pp on the frozen 2,000. It may not raise MAE by more than 75. Report both CIs.
- **Training filter:** keep matches with `crowns_same` and MAE ≤ 600 as "trusted". For other
  matches, use only the segment before the first crown or tower-HP divergence that can be detected.
  Report the trusted share by stratum.

**Ablations on dev, one at a time:** forms base vs deck; `tick_offset` 0 vs 22; command delay 0
vs 22; ability presses on vs off; tower troops on vs skipped; `elixir_slack` 20/40/80. Keep a
setting only if it improves dev, then confirm it once on test.

**Bookkeeping.** Write one JSON file per run under `research/` with the royalesim version,
provenance, card-table FNV, settings, metrics and CIs. Upload nothing.

## Sources

Fetched or read 2026-12-21.

- PyPI JSON: https://pypi.org/pypi/royalesim/json , https://pypi.org/pypi/royalegym/json ,
  https://pypi.org/pypi/royaleimitate/json , https://pypi.org/pypi/royalelearn/json ,
  https://pypi.org/pypi/royaleviser/json
- GitHub org and repos (gh api): https://github.com/RoyaleGym (repos list, contributors, tags,
  releases, compare tag...HEAD, issues)
- RoyaleSim: `CHANGELOG.md`, `docs/engine.md`, `docs/mechanics.md`, `docs/calibration.md`,
  `docs/performance.md`, `docs/replay-parity.md`, `docs/card-coverage-queue.md`,
  `tests/dark_magic.rs`, `tests/enchant_claim.rs`, `src/py.rs`, `tools/make_replay_fixture.py` —
  https://github.com/RoyaleGym/RoyaleSim ; issues #1–#7 —
  https://github.com/RoyaleGym/RoyaleSim/issues
- RoyaleGym: `CHANGELOG.md`, `docs/site/pages/accuracy.md` — https://github.com/RoyaleGym/RoyaleGym
  (rendered at https://royalegym.github.io/RoyaleGym/)
- RoyaleLearn, RoyaleImitate: `CHANGELOG.md` — https://github.com/RoyaleGym/RoyaleLearn ,
  https://github.com/RoyaleGym/RoyaleImitate
- crforge: README, `conformance/README.md`, badge JSON
  https://raw.githubusercontent.com/voonhous/crforge/badges/badge-17.456.261212.json (and 261213) —
  https://github.com/voonhous/crforge
- itzik123/ClashRoyaleAi README: https://github.com/itzik123/ClashRoyaleAi ;
  Sterling-Wong/CR-online-benchmark: https://github.com/Sterling-Wong/CR-online-benchmark
- Local installed packages: `.venv/lib/python3.13/site-packages/` — `royalesim/__init__.py`,
  `royalesim/data/derived/cards-160635007-20261103.json` (provenance, thin_slice, card rows),
  `royalesim-0.1.73.dist-info/{METADATA,licenses/THIRD_PARTY_NOTICES.md}`,
  `royalegym/{env,opponents,evaluate,selfplay,replay,render,landing,state_mutator,reward,done_condition,obs,action,rust_engine,protocol}.py`,
  `royalelearn/{determinism.py,ladder/*.py,rollout/{scripted,farm}.py}`,
  `royaleimitate/{replays,split,cloning,references,warm_start,public_log}.py`,
  `royaleimitate/replay_cards.json`
- Runtime probe: `royalesim.client_arms(...)`, `Battle.reset.__text_signature__`,
  `Battle.provenance()`, catalogue against `royaleimitate.replays.CARD_NAMES` (venv Python)
- Repo: `pipeline/royale_env.py`, `pipeline/replay_resim.py`, `pipeline/royale_runtime.py`,
  `pipeline/crforge_core.py`, `scratchpad/gauntlet/L71/royale_update_20261005/build_manifest.json`,
  `scratchpad/gauntlet/L73/royale_update_20261006/build_manifest.json`
- Data (local, read-only, aggregates only): `data/il_replay_1115/replays/part-000000.parquet`,
  `part-000017.parquet` (`payload_json`: deck card keys and tower cards)
- Prior research: `research/2026-12-20-live-and-training/D6-sim-and-data-validity.md`
- Not read: the private RoyaleLive recordings; crforge's coverage-set data (not public); RoyaleSim
  GitHub Release notes (empty bodies).
