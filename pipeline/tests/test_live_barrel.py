"""BarrelWatch.update_dets: two detections moving away from the enemy king along one line -> the target tower."""
import numpy as np

from pipeline.live.barrel import KING_PX, BarrelWatch, answer_spot


def _p(x, y):
    return np.array([float(x), float(y)])


def test_barrel_rising_then_falling_left_is_confirmed_then_answered_once():
    w2 = BarrelWatch()
    assert w2.update_dets(37.0, [(_p(304, 212), 0.75)]) is None             # rises above the king first (auto20)
    th2 = w2.update_dets(37.5, [(_p(240, 372), 0.6)])                        # first point past MIN_Y, falling
    assert th2 is not None and th2.tower == "L"
    w2 = BarrelWatch()
    w2.update_dets(37.5, [(_p(240, 372), 0.6)])
    th2 = w2.update_dets(38.0, [(_p(208, 468), 0.6)])
    assert th2 is not None and th2.tower == "L" and th2.x == 3.5
    w2.answered(38.0)
    assert w2.update_dets(38.5, [(_p(200, 560), 0.8)]) is None              # same barrel, answered


def test_static_upward_or_sideways_is_not_a_barrel():
    w = BarrelWatch()
    for t in (1.0, 1.5, 2.0):
        w.update_dets(t, [(_p(560, 276), 0.7)])                              # scenery peak
    assert w.update_dets(2.5, [(_p(560, 276), 0.7), (_p(528, 436), 0.7)]) is None   # static one never pairs
    w = BarrelWatch()
    w.update_dets(10.0, [(_p(500, 600), 0.9)])
    assert w.update_dets(10.5, [(_p(500, 450), 0.9)]) is None               # moving up the screen
    w = BarrelWatch()
    w.update_dets(10.0, [(_p(300, 400), 0.9)])
    assert w.update_dets(10.5, [(_p(500, 420), 0.9)]) is None               # sideways


def test_skeleton_barrel_in_lane_close_to_tower():
    from pipeline.live.perception import Detection
    w = BarrelWatch()
    far = Detection("skeleton_barrel", 1, 14.5 / 18, 15.0 / 32, 0.8, "skeleton_barrel")
    near = Detection("skeleton_barrel", 1, 14.0 / 18, 21.5 / 32, 0.8, "skeleton_barrel")
    assert w.skeleton_barrel(5.0, [far]) is None
    th = w.skeleton_barrel(6.0, [near])
    assert th is not None and th.tower == "R"
    w.answered(6.0)
    assert w.skeleton_barrel(7.0, [near]) is None


def test_answer_spots():
    from pipeline.live.barrel import BarrelThreat
    th = BarrelThreat("R", 14.5, 1.0)
    assert answer_spot("the_log", th) == (14.5, 28.5) and answer_spot("electro_spirit", th) == (14.5, 23.5)
