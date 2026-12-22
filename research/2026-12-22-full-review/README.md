# Full project review, 2026-12-22

Five independent, read-only reviewers. `reports/`: their final reports as written (data, inputs, method, live, play).
`scripts/<area>/`: what they ran, as is; most were run from a scratch folder, so paths and inputs may need changing.
`scripts/recheck/`: the main session's own re-measurement of the claims that drive decisions:

- `logs_and_forms.py`: own unit read after a play, Tesla landing offset, gate on quiet boards, barrel answers at dead towers.
- `own_unit_and_pocket.py`: gate with the just-played unit added (142 of 617 plays would not fire); wrong-side pocket cells
  (d256x4 25 of 78, d256x6 2 of 91, fine-tune 3 of 93).

`scripts/live/sim.py` drives the real `run_live` loop on saved frames with a fake phone and clock.
Row flags of the 35k training set are on the GPU box: `~/clashai/logs/review_2026-12-22/`.
