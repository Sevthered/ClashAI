# Reader-noise sim experiment — plan (2026-12-21)

Tier: one session (sim-only eval, reversible, nothing outward-facing) -> short plan, no grilling.

**Problem.** Owner (operator of the live bot) sees live misplays and asks whether "the problem is basically the
reading model". Today the live d256x4 generalist plays at 4.5-5.85 elixir at tau 0.65 while the same model in the
sim plays at 6.5 and wins 62% (R3). Nobody knows which perception error costs what. **Success:** a table of win
rate per noise arm vs the clean arm on paired seeds, so the next fix is chosen by measured cost.

**Measured live noise** (decision logs `data/live_logs/ranked13.jsonl`, `ranked14.jsonl`; enemy detections):
enemy units per read 1.63 / 1.41 (training rows 2.4); one-read detections 41% / 31% (junk proxy); dropout of a unit
seen on the reads before and after 23% / 27%; 39 / 46 distinct enemy names in one match (8-card decks); unit hp
always fed 1.0 (known flag); my own Archers read as enemy (wrong team) seen in m14; real action delay 1.2-1.8 s
from the decision frame (frames of m14, the Log ghost -> solid) while the agent leads enemies by 0.5 s.

**Design.** The panel already has a noise hook (`e1_eval.Match.prepare`, `live_view(bs, rng_obs, deck,
cfg["noise"])`, e1_eval.py:1208) but search_s0 switches it all off, its rates are fixed (recall 0.855,
precision 0.886, an older detector) and several components (conf redraw, side unknown, elixir floor, opp elixir
None) are NOT what the live agent feeds. So: a new pure layer `pipeline/live_noise.py` (BoardState -> BoardState,
rates as parameters, matching what `pipeline/live/agent.py` feeds), applied right after line 1208 for the
LEARNER only (its own cfg key; the opponent's cfg and the engine state stay clean; `rng_obs` is per side).

In scope:
- P1 `live_noise` spec + apply: recall (drop each unit), junk (spurious enemy units, class drawn from the
  detector vocab, near a real unit or uniform), position sigma, wrong team flip, unit hp forced to 1.0 -> S1
- P2 search_s0 flags `--obs-noise SPEC`, `--learner-delay-ticks N`, `--learner-extrap-ticks N` (learner only),
  recorded in run.json -> S2
- P3 arm runner script + summary table (win, Wilson 95%, paired diff vs clean, elixir at play if recorded) -> S3
- P4 write-up `RESULTS.md` here + RESULTS.md index line + memory note -> S3
- P5 noise-robust fine-tune (train on noised boards) -> later (only if S3 shows reader noise is the big cost)
- P6 spells / opponent-play noise for feature_version >= 4 models -> out (d256x4 is a gen model; the PublicObserver
  path reads raw state, so this layer does not touch it; stated as a limit)

Arms (X-Bow 3.0 forms learner = d256x4, vs frozen d256x4 on census decks, tau 0.65, seeds 0:200 paired):
A0 clean · A1 recall 0.75 · A2 recall 0.6 · A3 junk 0.35 per real unit · A4 position 0.45 tiles · A5 wrong team
0.15 · A6 unit hp 1.0 · A7 delay 30 ticks, extrap 10 (live mismatch) · A8 delay 30, extrap 30 (corrected lead)
· A9 all live (A2+A3+A4+A5+A6+A7).

Appetite: ~3 h build + ~1 h box CPU (2,000 matches, 12 workers). Cut order: A5, A4, A8, then seeds 200 -> 120.

Slices:
- S1 `pipeline/live_noise.py` + `pipeline/tests/test_live_noise.py` — check: `pytest pipeline/tests/test_live_noise.py`
  -> rates within tolerance on a synthetic board (10k draws), empty spec = identity, deterministic per seed,
  opponent-side and towers untouched where specified.
- S2 search_s0 wiring — check: unit test that `_init_worker`-built learner cfg carries the noise and the opponent
  cfg does not (shown failing before the change); box smoke `--seeds 0:4` twice with no noise flag vs
  `--obs-noise none` -> identical matches.jsonl outcomes; `--obs-noise recall=0.6` runs and differs.
- S3 `logs/noise_panel.sh` on the box + `tools/noise_table.py` — check: summary.json per arm with n = 200,
  table written to `RESULTS.md`.

Out of scope: changing the live agent; retraining; spell / barrel / tunnel visibility (no sim analogue yet).
Stop and ask when: the clean arm's win rate is far (>10 points) from R3's 62% at tau 0.65 (setup differs), or a
noise arm can't be applied without touching the opponent's view.

End-to-end check: `RESULTS.md` table from the real box runs (A0..A9, n each), with the commit SHA it ran on.
