"""pipeline.live.names: tracks and deck evidence fix flickering names; a clear new unit still gets its own name."""
import numpy as np
import pytest

from pipeline.live.names import EnemyNamer, unit_share
from pipeline.live.perception import Detection

UNITS = ["skeleton", "bat", "guard", "goblin_giant", "witch"]
FREQ = {"opponents": 10, "cards": {"skeletons": 5, "bats": 2, "witch": 3, "goblin_giant": 1}}


def namer():
    return EnemyNamer(UNITS, {u: u + "_key" for u in UNITS}, FREQ, {u: 0.02 for u in UNITS})


def det(x=9.0, y=16.0, side=1, **scores):
    p = np.array([scores.get(u, 0.01) for u in UNITS], np.float32)
    n = UNITS[int(p.argmax())]
    return Detection(n + "_key", side, x / 18, y / 32, float(p.max()), n, scores=p if side == 1 else None)


def test_one_bad_read_on_a_track_keeps_the_name():
    n = namer()
    for i in range(4):
        n.update(i * 0.5, [det(y=10 + i * 0.5, skeleton=0.6, bat=0.1)])
    d = det(y=12.0, skeleton=0.3, bat=0.45)
    assert n.update(2.0, [d]) == [("bat", "skeleton")] and (d.bab, d.key) == ("skeleton", "skeleton_key")


def test_deck_evidence_names_an_ambiguous_new_unit_and_reset_forgets_it():
    n = namer()
    for i in range(12):
        n.update(i * 2.0, [det(x=3.0, bat=0.7)])                # far apart in time: new tracks, a deck with Bats
    a = det(x=14.0, bat=0.40, guard=0.42)
    n.update(40.0, [a])
    assert a.bab == "bat"
    n.reset()
    assert not n.tracks and n.evidence.sum() == 0


def test_a_clear_unit_never_seen_before_keeps_its_name():
    n = namer()
    for i in range(20):
        n.update(i * 2.0, [det(x=3.0, skeleton=0.7)])
    d = det(x=14.0, goblin_giant=0.7, skeleton=0.02)
    assert n.update(60.0, [d]) == [] and d.bab == "goblin_giant"


def test_my_units_and_detections_without_scores_are_left_alone():
    n = namer()
    mine, bare = det(side=0, bat=0.5), Detection("k", 1, 0.5, 0.5, 0.5, "bat")
    assert n.update(0.0, [mine, bare]) == [] and (mine.bab, bare.bab) == ("bat", "bat")


def test_two_units_side_by_side_keep_their_own_tracks():
    n = namer()
    for i in range(5):
        a, b = det(x=8.0, y=10 + i, skeleton=0.6), det(x=9.0, y=10 + i, witch=0.6)
        n.update(i * 0.5, [a, b])
        assert (a.bab, b.bab) == ("skeleton", "witch")


def test_shipped_tables_cover_the_detector():
    import json
    from pipeline.live import names as N
    from pipeline.live.perception import detector_units, game_data
    freq = json.loads(N.FREQ.read_text())
    assert set(freq["cards"]) <= set(game_data()["cards"]) and freq["opponents"] >= 30
    assert (unit_share(detector_units(), freq) > 0).all()
    assert len(set(json.loads(N.BACKGROUND.read_text())) & set(detector_units())) > 100
