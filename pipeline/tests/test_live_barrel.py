"""BarrelWatch.update_dets: two detections moving away from the enemy king along one line -> the target tower."""
import numpy as np

from pipeline.live.barrel import KING_PX, BarrelWatch, answer_spot


def _p(x, y):
    return np.array([float(x), float(y)])


def test_barrel_rising_then_falling_left_is_confirmed_then_answered_once():
    w2 = BarrelWatch()
    assert w2.update_dets(37.0, [(_p(304, 212), 0.75)]) is None             # rises above the king first (auto20)
    th2 = w2.update_dets(37.5, [(_p(240, 372), 0.7)])                        # first point past MIN_Y, falling
    assert th2 is not None and th2.tower == "L"
    w2 = BarrelWatch()
    w2.update_dets(37.5, [(_p(240, 372), 0.7)])
    th2 = w2.update_dets(38.0, [(_p(208, 468), 0.7)])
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


def test_log_cast_time_follows_the_launch_sighting_and_the_threat_waits():
    """auto25 m7 t158: cast at confirmation, before the throw; the Log passed before the third goblin landed."""
    from pipeline.live.barrel import LOG_AFTER_LAUNCH_S, PENDING_S
    w = BarrelWatch()
    w.update_dets(37.0, [(_p(304, 212), 0.75)])                             # launch sighting near the king
    th = w.update_dets(37.5, [(_p(240, 372), 0.7)])
    assert th is not None and abs(th.cast_at - (37.0 + LOG_AFTER_LAUNCH_S)) < 1e-9
    th2 = w.update_dets(38.0, [])                                            # no detection: still pending
    assert th2 is th
    assert w.update_dets(37.5 + PENDING_S + 0.1, []) is None                 # gone after PENDING_S


def test_no_launch_sighting_casts_at_confirmation():
    w = BarrelWatch()
    w.update_dets(37.5, [(_p(240, 372), 0.7)])
    th = w.update_dets(38.0, [(_p(208, 468), 0.7)])
    assert th is not None and th.cast_at == 38.0


def test_no_barrel_watch_against_a_complete_deck_without_barrels():
    from types import SimpleNamespace
    from pipeline.live.agent import barrel_threat

    class W:
        calls = 0

        def update(self, t, img):
            W.calls += 1
            return "threat"

        def skeleton_barrel(self, t, units):
            return None

    opp = SimpleNamespace(cycle=SimpleNamespace(state=lambda: {"complete": True, "deck": ["knight"] * 8}))
    assert barrel_threat(W(), opp, 1.0, None, []) is None and W.calls == 0
    opp = SimpleNamespace(cycle=SimpleNamespace(state=lambda: {"complete": False, "deck": ["knight"]}))
    assert barrel_threat(W(), opp, 1.0, None, []) == "threat"
    opp = SimpleNamespace(cycle=SimpleNamespace(state=lambda: {"complete": True, "deck": ["goblin_barrel"] + ["k"] * 7}))
    assert barrel_threat(W(), opp, 1.0, None, []) == "threat"


def test_a_weak_pair_does_not_confirm():
    """auto25 m7 t158: a 0.51 near-king peak and a 0.55 detection confirmed a barrel ~0.4 s before the real throw."""
    w = BarrelWatch()
    w.update_dets(10.0, [(_p(336, 180), 0.51)])
    assert w.update_dets(10.5, [(_p(400, 372), 0.55)]) is None
    assert w.update_dets(11.0, [(_p(420, 468), 0.8)]) is None              # its partner (0.55) is too weak
    assert w.update_dets(11.5, [(_p(440, 560), 0.8)]) is not None          # two strong ones confirm


def test_a_seen_goblin_barrel_makes_the_watch_sensitive():
    from types import SimpleNamespace
    from pipeline.live.agent import barrel_threat
    from pipeline.live.barrel import PAIR_MIN_SCORE, THR
    w = BarrelWatch()
    w.update = lambda t, img: None
    opp = SimpleNamespace(cycle=SimpleNamespace(state=lambda: {"complete": False, "deck": ["knight"]}))
    barrel_threat(w, opp, 1.0, None, [])
    assert w.min_pair == PAIR_MIN_SCORE
    opp = SimpleNamespace(cycle=SimpleNamespace(state=lambda: {"complete": False, "deck": ["goblin_barrel"]}))
    barrel_threat(w, opp, 1.0, None, [])
    assert w.min_pair == THR
