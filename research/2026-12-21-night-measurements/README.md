# Night 2026-12-21 measurement scripts

One-off analysis scripts behind the wiki findings of 2026-12-21 night (hosted wiki: findings
`2026-12-21-box-finetune-and-noise`, `2026-12-21-full-review`, `2026-12-21-flight-detectors`). They were run from a
scratchpad; paths inside are absolute and some expect copies of box results. Kept so the numbers can be re-derived.

- `paired_panel.py`: paired per-seed win differences between sim panel runs (`matches.jsonl`, tag = seed).
- `tower_ab.py`: old vs new tower reader over auto23 matches (cost per frame, enemy King reads, final tracker state).
- `tower_dump.py`: per-frame tower reads of auto23 matches (in-battle frames) for tracker replays.
- `tracker_replay.py`: old vs new TowerTracker on dumped reads, scored against the battle log (battleTime = match END).
- `barrel_timing.py`, `barrel_timing2.py`: BarrelWatch replayed at 2 Hz over labelled flights; confirm / cast time
  relative to the first goblin read.
- `barrel_scores.py`: confirming-pair detection scores, labelled true flights vs live false alarms.
- `cmp_offline.py`: compare two `run_offline` decision logs frame by frame.
