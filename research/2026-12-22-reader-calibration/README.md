# Reader-noise calibration (2026-12-22)

Ground truth: the crimson level badge the game draws on every enemy unit (`badges.py`, templates for levels 9-11 = all
auto24 opponents; about 2-3% of badges, half covered, are missed). Inputs: cached raw reads of auto24/25
(`../2026-12-22-auto25-regression/cache_reads.py`). Run with `PYTHONPATH=.` from the repo root.

1. `run_badges.py READS OUT.pkl`: badges on every read (5,556 reads, 16 matches).
2. `match.py`: reader detections (own-play fix applied, spells dropped) assigned to badges.
3. `stats1.py`, `stats2.py`, `names.py`: recall, crowding, persistence, position, false detections, impossible names.
4. `closure.py`: noise specs on the recorded true boards against the live reader, after the agent's one-read hold.

Result: `pipeline.live_noise.CALIBRATED`. The reads predate the 2026-12-22 goblin fix at my princess towers.
