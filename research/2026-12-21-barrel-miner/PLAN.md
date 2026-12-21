# Goblin Barrel and Miner detector — plan (2026-12-21)

Tier: multi-session (new model + data). No grilling: problem, owner and success are already set in the session,
and the open choices are technical (decided below with reasons). Builds on research D8 (approach 2: own small
detector, own frames, no AGPL / Ultralytics code).

**Problem.** The live bot only reacts to a Goblin Barrel or a Miner once the goblins or the Miner are on the board
(BuildABot has no in-flight barrel or tunnel class). With a 1.2-1.9 s tap-to-live delay (measured, matches 14-15)
the answer always lands late. **Success:** the agent sees a barrel in flight / a Miner tunnelling, predicts where and
when it lands, and its answer (Log for a barrel; Knight / Tesla / Log for a Miner) is live at landing time.

**Measured (auto18, 39 s):** the barrel is a large wooden sprite (~1.5 tiles) flying from the enemy king tower to my
left princess; visible from ~2.6 s before the goblins are first read. Path = straight line king -> landing point.

**Decisions.**
- Model: our own tiny CenterNet-style heatmap detector in our torch code (no third-party detector licence), 2 classes
  (`barrel_flight`, `miner_tunnel`), arena crop downscaled, trained on the 3080 Ti, exported to ONNX, run in the agent
  at each read (target <= 20 ms on Mac CPU).
- Labels: AUTOMATIC from the physics prior, then checked by eye on montages. A landing (goblins / Miner first read
  deep in my half) fixes the end of a straight path from the enemy king tower; frame differencing along that segment
  in the preceding ~3 s finds the moving object and gives its box. Synthetic boost: cut-outs of our own labelled
  barrels pasted on our own arena frames along random king -> target paths (D8 §4; never APK assets).
- Data stays local and private (D8 §4 position). Frames keep the agent's 4 fps saver.

In scope:
- P1 landing-event finder from decision logs (goblin group appearing deep in my half within 1 s; first Miner read
  deep in my half) -> S1
- P2 auto-labeller: frames before each landing, diff along king -> landing segment, boxes + montage for review -> S1
- P3 dataset builder (positives, hard negatives: same match without flight, other matches) + synthetic paste -> S2
- P4 detector train / eval / ONNX export -> S2
- P5 runtime: detector in the agent, track across reads, predict landing point + ETA from the ray and speed -> S3
- P6 answer rule (Log timed to land with the goblins; Miner answer), logged as `rule: barrel|miner` -> S3
- P7 Miner examples: none yet (no Miner opponent in saved frames) -> S1 collects when seen; model class may train later
- P8 feeding the model a spell token instead of a rule -> later (needs training rows with in-flight barrels)

Slices:
- S1 `pipeline/live/flight_label.py` + test — check: on auto18 the 3+ barrel landings yield boxes on >= 80% of the
  frames where the barrel is visible (eyeballed on montages), no box on frames without a barrel.
- S2 `pipeline/flight_det.py` (dataset, model, train, export) — check: held-out match recall >= 0.8 per barrel event
  (>= 1 hit in its flight), false events <= 1 per match on matches with no barrel; ONNX <= 20 ms on Mac CPU.
- S3 agent integration — check: offline replay on a held-out match logs a predicted landing within 2 tiles and
  0.5 s of the goblins' first read; live: a barrel answered with the Log on the goblins.

Appetite: ~2 days. Cut order: synthetic paste, Miner class (ship barrel-only), then the S3 rule tuning.
Stop and ask when: fewer than ~15 barrel events after 2 days of auto-queue (data starved), or the detector can't
reach the S2 gate.
End-to-end check: a live match where a barrel is seen in flight, predicted, and answered with a Log that hits the
goblins (frames + log line).
