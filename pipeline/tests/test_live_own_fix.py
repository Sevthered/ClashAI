"""LivePolicy.own_fix: an enemy-channel detection of my own card near where I played it is mine -- for 40 s for my
buildings, only a few seconds for troops (review 2026-12-21: an enemy Knight reaching my Knight's spot was flipped)."""
from types import SimpleNamespace

from pipeline.live.agent import OWN_PLAY_S, OWN_TROOP_S, LivePolicy
from pipeline.live.perception import Detection


def _pol(plays):
    pol = LivePolicy.__new__(LivePolicy)
    pol.slot_of_bab = {"x_bow": 0, "knight": 1}
    pol.units_of = {"x_bow": {"x_bow"}, "knight": {"knight"}}
    pol.done = [(int(t * 20), slot, x / 18, y / 32) for t, slot, x, y in plays]
    return pol


def _det(bab, x, y):
    return Detection(bab, 1, x / 18, y / 32, 0.9, bab)


def test_own_building_flips_for_forty_seconds():
    pol = _pol([(10.0, 0, 3.5, 20.5)])
    r = SimpleNamespace(t_sec=10.0 + OWN_PLAY_S - 1, units=[_det("x_bow", 3.5, 20.5)])
    pol.own_fix(r)
    assert r.units[0].side == 0


def test_enemy_troop_at_my_troops_spot_later_stays_enemy():
    pol = _pol([(10.0, 1, 9.5, 20.5)])
    soon = SimpleNamespace(t_sec=10.0 + OWN_TROOP_S - 1, units=[_det("knight", 9.5, 20.5)])
    pol.own_fix(soon)
    assert soon.units[0].side == 0                       # my Knight read on the enemy channel right after I played it
    later = SimpleNamespace(t_sec=10.0 + OWN_TROOP_S + 5, units=[_det("knight", 9.5, 20.5)])
    pol.own_fix(later)
    assert later.units[0].side == 1                      # an enemy Knight there 9 s later is the enemy's


def test_a_future_play_never_flips():
    pol = _pol([(50.0, 0, 3.5, 20.5)])                    # a clock jump back must not make every play 'recent'
    r = SimpleNamespace(t_sec=20.0, units=[_det("x_bow", 3.5, 20.5)])
    pol.own_fix(r)
    assert r.units[0].side == 1
