"""BarrelWatch.update_dets: two detections moving away from the enemy king along one line -> the target tower."""
import numpy as np

from pipeline.live.barrel import KING_PX, BarrelWatch, answer_spot


def _along(tower_px, frac):
    return KING_PX + frac * (np.asarray(tower_px, float) - KING_PX)


def test_left_tower_barrel_confirmed_on_second_detection_then_answered_once():
    w = BarrelWatch()
    assert w.update_dets(37.5, [(_along((179, 825), 0.3), 0.8)]) is None
    th = w.update_dets(38.0, [(_along((179, 825), 0.5), 0.8)])
    assert th is not None and th.tower == "L" and th.x == 3.5
    w.answered(38.0)
    assert w.update_dets(38.5, [(_along((179, 825), 0.7), 0.8)]) is None   # same barrel, answered


def test_static_or_backwards_or_off_line_is_not_a_barrel():
    w = BarrelWatch()
    p = _along((538, 825), 0.5)
    w.update_dets(10.0, [(p, 0.9)])
    assert w.update_dets(10.5, [(p + 3, 0.9)]) is None                     # not moving away
    w = BarrelWatch()
    w.update_dets(10.0, [(_along((538, 825), 0.6), 0.9)])
    assert w.update_dets(10.5, [(_along((538, 825), 0.4), 0.9)]) is None   # toward the king
    w = BarrelWatch()
    w.update_dets(10.0, [(np.array([600.0, 300.0]), 0.9)])
    assert w.update_dets(10.5, [(np.array([700.0, 330.0]), 0.9)]) is None  # heading off the board, no tower


def test_answer_spots():
    from pipeline.live.barrel import BarrelThreat
    th = BarrelThreat("R", 14.5, 1.0)
    assert answer_spot("the_log", th) == (14.5, 28.5) and answer_spot("electro_spirit", th) == (14.5, 23.5)
