# Enemy unit names (2026-12-22)

Shipped as `pipeline/live/names.py`, on by default since 2026-12-22 evening (agent `--no-name-fix` = off). Truth: official opponent decks (battle log);
the right name of a detection = the unit of that deck that fits its whole track best. Run with `PYTHONPATH=.`.

1. `cache_scores.py OUT RUN[:FIRST-LAST]`: the detector's score for every name at each enemy detection.
2. `namer.py`: research namer and scorer. `sweep.py`: variants, trained on one run and tested on the other.
3. `tune.py`, `guard.py`, `cap.py`: settings, chosen on auto23 and read on auto24.
4. `module_check.py SCORES [--write]`: the shipped module on the same reads, units that get worse, opponent deck tracker;
   `--write` rebuilds `unit_background.json` from auto23. `opp_card_freq.json` comes from `names.build_freq`.

Tried and dropped: a learned correction of the detector's confusions (40-66% right on opponents not trained on, below the
67-70% of no change: it learned the training opponents' decks), and keeping every confident read (lost more than it saved).
