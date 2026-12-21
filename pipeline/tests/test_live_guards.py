"""guards.SiegeWatch (threat trigger) and reserve_mask (elixir reserve)."""
import numpy as np

from pipeline.live import guards as G
from pipeline.live.perception import Detection


def _det(bab, x, y, side=1, held=False):
    return Detection(bab, side, x / 18, y / 32, 0.8, bab, held=held)


def test_siege_needs_two_reads_and_the_river():
    w = G.SiegeWatch()
    assert w.update(162.0, [_det("x_bow", 15.4, 13.1)]) is None        # one read: maybe junk
    assert w.update(162.5, [_det("x_bow", 15.3, 13.0)]) == (15.3, 13.0)
    assert w.seen_siege and w.threat_since == 162.5


def test_back_line_siege_is_seen_but_no_threat():
    w = G.SiegeWatch()
    w.update(10.0, [_det("mortar", 9.0, 5.0)])
    assert w.update(10.5, [_det("mortar", 9.0, 5.0)]) is None
    assert w.seen_siege


def test_held_and_my_own_do_not_count():
    w = G.SiegeWatch()
    for t in (1.0, 1.5, 2.0):
        w.update(t, [_det("x_bow", 15.0, 13.0, held=True), _det("x_bow", 2.5, 19.5, side=0)])
    assert w.threat is None and not w.seen_siege


def test_threat_ends_after_gone_and_force_budget():
    w = G.SiegeWatch()
    w.update(10.0, [_det("x_bow", 15.0, 13.0)])
    w.update(10.5, [_det("x_bow", 15.0, 13.0)])
    assert w.should_force(10.5)
    w.answered(10.5)
    assert not w.should_force(12.0)                       # FORCE_GAP_S
    assert w.should_force(10.5 + G.FORCE_GAP_S)
    w.answered(14.5)
    assert not w.should_force(30.0)                       # MAX_FORCED used
    assert w.update(10.5 + G.SIEGE_GONE_S + 0.5, []) is None
    assert w.forced == [] and w.seen_siege


def test_reserve_blocks_spend_below_reserve_when_quiet():
    costs = [6, 4, 3, 3, 4, 1, 1, 2]
    allowed = np.ones(8, bool)
    m = G.reserve_mask(allowed, costs, 6.0, [_det("skeleton", 5, 9)], 4.0)
    assert m.tolist() == [False, False, False, False, False, True, True, True]


def test_reserve_off_when_defending_leaking_or_zero():
    costs = [6, 4, 3, 3, 4, 1, 1, 2]
    allowed = np.ones(8, bool)
    assert G.reserve_mask(allowed, costs, 6.0, [_det("hog_rider", 4, 20)], 4.0).all()
    assert G.reserve_mask(allowed, costs, 9.0, [], 4.0).all()
    assert G.reserve_mask(allowed, costs, 2.0, [], 0.0).all()
    assert not G.reserve_mask(allowed, costs, 6.0, [_det("hog_rider", 4, 20, held=True)], 4.0)[0]
