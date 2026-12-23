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


def test_barrels_are_answered_whatever_the_tracked_deck_says():
    """Tracked "complete" decks are often wrong (battle log 2026-12-22): they must not switch the watch off."""
    from types import SimpleNamespace
    from pipeline.live.agent import barrel_threat

    def watch(goblin, skeleton):
        return SimpleNamespace(update=lambda t, img: goblin, skeleton_barrel=lambda t, units: skeleton)

    for complete, deck in ((True, ["knight"] * 8), (False, ["knight"]), (True, ["goblin_barrel"] + ["k"] * 7)):
        opp = SimpleNamespace(cycle=SimpleNamespace(state=lambda c=complete, d=deck: {"complete": c, "deck": d}))
        assert barrel_threat(watch("goblin", None), opp, 1.0, None, []) == "goblin"
        assert barrel_threat(watch(None, "skeleton"), opp, 1.0, None, []) == "skeleton"
        assert barrel_threat(watch(None, None), opp, 1.0, None, []) is None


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


def _feed(w, seq):
    import numpy as np
    return [w.update_dets(t, [(np.array([x, y], float), s)]) for t, x, y, s in seq]


def test_launch_rule_takes_a_weak_barrel_that_left_the_king():
    # auto27 match 3: missed live by 0.03 (pair 0.62 / 0.71, strict 0.65)
    seq = [(0.0, 336, 148, 0.57), (0.5, 304, 148, 0.59), (1.0, 272, 212, 0.62), (1.5, 272, 308, 0.71)]
    from pipeline.live.barrel import BarrelWatch
    assert _feed(BarrelWatch(), seq)[-1] is None
    th = _feed(BarrelWatch(launch_rule=True), seq)[-1]
    assert th is not None and th.tower == "L"


def test_launch_rule_ignores_a_weak_pair_that_never_left_the_king():
    # auto27 match 1: a Skeleton Army spawning at the bridge, after their barrel had been seen (threshold 0.5)
    from pipeline.live.barrel import THR, BarrelWatch
    seq = [(0.0, 464, 468, 0.71), (0.5, 464, 500, 0.57)]
    assert _feed(BarrelWatch(min_pair=THR), seq)[-1] is not None
    assert _feed(BarrelWatch(min_pair=THR, launch_rule=True), seq)[-1] is None


def test_no_answer_at_a_tower_already_down():
    """10 of 25 live barrel casts went to a ruin; the barrel was flying to my King (auto27 match 1, 135 s)."""
    from types import SimpleNamespace
    from pipeline.live.agent import barrel_threat
    from pipeline.live.barrel import BarrelThreat
    opp = SimpleNamespace(cycle=SimpleNamespace(state=lambda: {"deck": []}))
    for tower, dead in (("L", 1), ("R", 2)):
        bw = SimpleNamespace(update=lambda t, img, tw=tower: BarrelThreat(tw, 3.5, t), skeleton_barrel=lambda t, u: None)
        alive = [True] * 6
        assert barrel_threat(bw, opp, 1.0, None, [], alive).tower == tower
        alive[3 - dead] = False                             # the other lane's tower does not matter
        assert barrel_threat(bw, opp, 1.0, None, [], alive).tower == tower
        alive[dead] = False
        assert barrel_threat(bw, opp, 1.0, None, [], alive) is None
