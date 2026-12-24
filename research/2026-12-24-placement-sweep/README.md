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
