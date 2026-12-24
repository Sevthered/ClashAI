# Placement sweep: can RoyaleSim say which placements stop an attack? (2026-12-24)

Yes. One card: every own tile x every tick in 5-25 s on the box (6 workers, training running). `sweep.py`; `clip2_pairs.py` for two cards.
Checked against two TikTok clips of @clash_perfect (their simulator is unknown; it may be the same engine).

| Clip | They show | RoyaleSim 0.1.73, level 11 |
|---|---|---|
| Bats v Princess, right bridge | 222 tiles x 36 frames, 2 full defences: 1 tile, 1.55 and 1.60 s; 1.65 s = 1 tower hit | 222 tiles x 36 ticks, the same tile and the same 2 ticks; 1.65 s = 1 hit |
| Fire Spirit + Ice Golem v Battle Ram | 41 of 492,840,000; e.g. (3,14) + (1,6) on the same frame at 3.40 s = 0 damage | the same frame = 2 Barbarian hits (0 of all 222 x 222 tiles at 3.40 s); the same tiles do give 0 with the Ice Golem 0.05-0.10 s later at 3.35 s, 0.10-0.20 s at 3.30 s |

- Deterministic: 12 seeds, identical damage. Client tables 16.635, 17.456 and 17.456-20261207 give the same numbers on both clips
  (the newer two load on `royalesim.Battle(calibration_overrides=client_arms(v))`, not through `RustEngine`).
- Hog Rider at the left bridge (undefended 2219), best tile when the play may land +-0.3 s off (every 2nd tick): Tesla 0, Archers 317, Knight 634,
  Skeletons 634, Electro Spirit 1902. A Tesla tile that is perfect on its exact tick averages 453: score with timing error, never the single tick.
- Pairs by brute force: ~1,750 sims/s, so 492.8 M = ~78 h. Prune (few tiles, small time offsets).
- Not known: agreement with the REAL game. RoyaleSim publishes 98.8% of unit positions within a quarter tile (40 matches, version 0.1.10, towers
  left out, no evolutions or champions; https://royalegym.github.io/RoyaleGym/accuracy/). Clip 2 shows results can turn on one tick.
- Traps: no plays before tick 90 (start_tick 100); a tap beyond the river or on an own tower is accepted and MOVED (247 accepted, 222 land where tapped).

# The study: our deck, real levels, five attacks (2026-12-24, evening)

`attacks.py` (live logs -> attacks) -> `study.py table|real` on the box -> `report.py`; `lag_check.py`, `tesla_hog.py`. Own levels Knight 12, Archers 11,
X-Bow 11, Log 11, Tesla 10, Fireball 10, Skeletons 9, Electro Spirit 8, towers 9; enemy level = the most common of 81 opponents (Hog 11, others 10).
No evolutions. Tiles are (column, row), left lane, row 0 = our back line, row 14 = at the river.

## Does the sim agree with the real game? Roughly

- 39 lone bridge attacks replayed with our own units on the board and the agent's real replies: mean damage 420 in the sim, 482 live, rank correlation 0.57,
  30 of 39 within about one Hog hit (350). Good for averages over many attacks, not for one attack.
- **One number was fitted on (37 of) these same attacks:** a play lands 1.8 s after the decision, counted from the enemy's first sight. 1.2 s gives correlation 0.32 and
  half the live damage, 1.8 s 0.64; flat from 1.8 to 2.4.
- Teslas fit as tapped (15 v Hog: 613 sim, 626 live), NOT one tile left (> 1300), against the pre-A3 finding of 2026-12-23. Open.

## Best single card, landing 1.8-3.0 s after the enemy (mean tower damage, best tile)

| | nothing | Tesla | X-Bow | Archers | Knight | Skeletons | E-Spirit | Log | Fireball |
|---|---|---|---|---|---|---|---|---|---|
| Hog Rider (edge / bridge) | 2851 | **0** | **0** | 634 | 810 | 845 / 810 | 2534 | 1902 | 1268 |
| Princess | 1989 | 221 | 340 | 238 | 272 | 289 | 2074 | **153** | **153** |
| Battle Ram | 2534 | **0** | **0** | 502 | 521 | 1333 | 2320 | 2410 | 1295 |
| Royal Hogs | 3137 | 305 | **89** | 923 | 1213 | 1288 | 2523 | 1913 | 246 |
| Goblin Barrel | 1368 | 355 | 659 | 190 | 367 | 507 | 633 | **0** | 456 |

- Goblin Barrel: the live rule's Log tile (row 3) gives 0 for landings 1.8-3.0 s after the throw. Keep it.

## The agent against the best tile

- All 73 answered attacks: nothing 1816, the agent's replies 446 (5.5 elixir), the best single card in hand on its best tile 135. That last number uses hindsight
  (the tile is chosen per attack): an upper limit, not a target.
- **Tesla v Hog is the clear gap.** 15 attacks: agent 613 (live 626); ONE fixed tile for all of them, (8,11) or (5,7): 120. The agent mostly taps column 9.
- **Late, not only misplaced:** 10 decided within 1 s: 127; 5 later: 1584 (n is small). In 4 of those 5 it held Tesla and 6-9 elixir and the gate stayed at 0.02-0.51
  for ~1.5 s, then jumped to 0.83-0.99 with the Hog over the bridge.
- Row 14 (at the river) is the dangerous one when late: (9,14) 2566 against (8,11) 444 at 1.3-2.2 s.
- Other replies (Princess, Battle Ram, Royal Hogs): 1-6 attacks per card, too few to say.

# Faster sweeps, and why the Tesla is late (2026-12-24, 21:00-21:20)

- **5x faster, same numbers.** `fast.py`: reset and replay (0.19 ms + 12.8 us a tick) instead of loading a snapshot (2.4 ms of JSON parsing); stop when a tower
  falls; 14 workers. `fast.py check table.json 4`: 38,412 placements, 0 differ (a lost tower compares as lost), on the box AND on the Mac.
  Box ~1,000/s next to training, Mac M1 Pro ~1,500-1,900/s; 485/s before. Core scaling on the box: 8 workers 1,411, 16 workers 1,826.
- The Mac runs the same simulator: `~/.cache/clashai-sim/venv` (royalesim 0.1.73, royalegym 0.1.38), `ROYALE_RUNTIME=unpinned-linux`.
- `sweep_all.py`: our 8 cards against every card in the game, resumable, split over machines by percent. `report_all.py` reads it.
- **The live win-condition guard already forces an answer to a Hog** (`pipeline/live/guards.py`), so the fix is in its numbers, not a new rule:
  1. *Where:* `PULL_DX, PULL_Y, PULL_R = 2.5, 21, 3` aims at engine tile (6.5, 11) and lets the model choose within 3 tiles: it takes column 9 every time.
     Mean damage over the 39 Hogs: (9,11) 341, (9,14) 856, (8,11) 154.
  2. *When:* `WinconWatch` needs the Hog on two reads IN A ROW, and the reader often drops it for one. `guard_delay.py`: remembering a sighting for 1.3 s fires within
     1.1 s in 23 of 39 instead of 19, and speeds up 3 of the 5 late Tesla cases (one attack gets later: the matching needs care).
- **The retrain does not fix it so far.** `hog_replay.py CKPT TAU` feeds the logged reads to a checkpoint. d256x4 repeats its live replies. d256x6 at epoch 3 has the
  same late gates (0.01-0.4 for 1.5 s, then 0.78-0.93), and plays Tesla within 1.1 s in 5 of 20 (d256x4: 10 of 20). Run it again on the final checkpoint.

# Our 8 cards against the whole game (2026-12-24, 21:20)

2,223,729 placements in 13 minutes (box 1,226/s, Mac 1,788/s). Read `data/all_box.jsonl` + `data/all_mac.jsonl` with `report_all.py`. NOTE: a troop aimed at our tower
is moved to the bridge, so its (3,6) rows repeat the (3,17) ones (91 cards identical); counts below are per card, spells left out (no card of ours blocks them).

- 101 attacks, each ALONE at the left bridge (level 11, three at 10), answered on the best tile, landing 1.8-3.0 s later: **83 stopped by one card** (<= 100 mean damage),
  9 mostly (<= a third), 9 not: P.E.K.K.A, Three Musketeers, Royal Recruits, Elite Barbarians, Royal Giant, Golem, Electro Giant, Goblin Party Hut, PrinceBuff.
- Attacks each card can stop: Tesla 70, X-Bow 68, Knight 64, Archers 56, Fireball 37, Log 17, Skeletons 15, Electro Spirit 8.
- Few-tile answers (fragile): Giant v Tesla 1 tile, Prince v Knight 4, Mega Knight v Knight 12. Hog v Tesla 12, Balloon v Tesla 26.
- Best tile per attack is chosen with hindsight; real agreement is only known on average (39 attacks). Test before use.
- **13 workers on the box cut training from ~2,400 to ~1,340 rows/s for the whole run (~5 min lost). While it trains, sweep on the Mac.**

# Two-phone test of the real game (built 2026-12-24, not run yet)

`pipeline/live/duel.py`: the operator's two phones in an official friendly battle (both sides level 11). Phone A plays an attack on a fixed tile, phone B answers a fixed time later;
each trial logs the damage. Both taps wait the same server delay, so the gap between the landings is the gap between the taps: no fitted number needed.
First tests: Hog at (3,17) v Tesla on corners (8,11) / (9,11) / (9,14) at +1.0 and +2.0 s, and `none`. The attacker needs Hog + 7 spells (they leave nothing on the board).
The second phone needs its own device profile (`pipeline/live/devices/`) unless its screen has the Mi 9 SE's shape at 720x1280.

# Live change (owner's yes, 2026-12-24 21:30)

The guard's Tesla v Hog Rider goes on corner (8,11) / (10,11), and a Hog sighting survives a lost read (1.3 s). Hog only: at Royal Hogs, Ram Rider and Battle Ram column 9 is better.
`guard_replay.py auto24..29`, old v new guard on the same reads (with the memory still on for every win condition): 72 -> 80 forced answers, 6 earlier, 0 later. Not covered: a Tesla the model plays
by itself on the first read of a Hog (5 of the 15 studied) keeps its own tile.

# Two cards (2026-12-24, 21:37-21:50)

`pairs.py` (a search: random, hill steps, then 9 timings per finalist), 614,203 simulations in 12 minutes on the Mac with 4 workers while the live agent played (its 0.5 s read
interval did not move). `report_pairs.py data/pairs.jsonl data/all_box.jsonl data/all_mac.jsonl` prints the plays.

- Of the 9 attacks no single card stops, 8 have a pair with <= 100 mean damage; the ninth is Goblin Party Hut (best 1,057). Of the 9 "mostly" ones 7 do; for Princess and Dart
  Goblin a second card adds nothing: the first hit comes before anything lands.
- Attacks stopped per pair (of 18): Knight + Tesla 14, Tesla + X-Bow 14 (10 elixir), Archers + Tesla 13, Knight + X-Bow 13, Archers + X-Bow 11, Skeletons + Tesla 9.
- Fragile: Three Musketeers (Knight + Fireball mean 91, worst 204; Fireball + Log mean 91, worst 408).
- A lone attacker on an empty board, 10 elixir in the bank, and a search that can miss plays. Not checked against the real game.
