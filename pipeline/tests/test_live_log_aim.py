"""Log aim (match 14: Wall Breakers slipped under the Log) and lead through a missed read."""
from types import SimpleNamespace

from pipeline.live.agent import LOG_BEHIND, LOG_DELAY_S, LOG_MAX_Y, LivePolicy, log_aim_y
from pipeline.live.perception import Detection


def _det(bab, x, y, side=1):
    return Detection(bab, side, x / 18, y / 32, 0.9, bab)


def test_log_moves_behind_where_targets_will_be():
    a, b = _det("wall_breaker", 3.8, 16.5), _det("wall_breaker", 3.1, 16.1)
    a.vy = 2.2                                              # measured
    want = 16.5 + 2.2 * LOG_DELAY_S + LOG_BEHIND
    assert abs(log_aim_y([a, b], 3.5, 17.5, {}) - want) < 1e-9


def test_unmeasured_unit_uses_catalog_speed_and_cap():
    u = _det("wall_breaker", 3.5, 15.0)                     # still deploying at the bridge: no velocity
    assert abs(log_aim_y([u], 3.5, 17.5, {}, {"wall_breaker": 120}) - (15.0 + 2.0 * LOG_DELAY_S + LOG_BEHIND)) < 1e-9
    fast = _det("hog_rider", 3.5, 20.0)
    assert log_aim_y([fast], 3.5, 17.5, {}, {"hog_rider": 120}) == LOG_MAX_Y


def test_log_stays_when_targets_ahead_or_far_or_flying():
    ahead = [_det("hog_rider", 3.5, 14.0)]
    assert log_aim_y(ahead, 3.5, 17.5, {}) == 17.5
    other_lane = [_det("hog_rider", 14.5, 18.5)]
    assert log_aim_y(other_lane, 3.5, 17.5, {}) == 17.5
    deep = [_det("knight", 3.5, 21.0)]                      # at my tower: not a slip, a different play
    assert log_aim_y(deep, 3.5, 17.5, {}) == 17.5
    bats = [_det("bat", 3.5, 18.5)]
    assert log_aim_y(bats, 3.5, 17.5, {"bat": True}) == 17.5
    mine = [_det("knight", 3.5, 18.5, side=0)]
    assert log_aim_y(mine, 3.5, 17.5, {}) == 17.5


def test_lead_survives_one_missed_read():
    pol = LivePolicy.__new__(LivePolicy)
    pol.prev_enemy, pol.lead_s = [], 0.5
    pol.lead(SimpleNamespace(t_sec=9.0, units=[_det("wall_breaker", 3.5, 14.3)]))
    pol.lead(SimpleNamespace(t_sec=9.5, units=[]))           # missed
    r = SimpleNamespace(t_sec=10.0, units=[_det("wall_breaker", 3.5, 16.3)])
    out = pol.lead(r)
    assert out["moved"] == 1
    assert abs(r.units[0].y * 32 - (16.3 + 2.0 * 0.5)) < 1e-6   # 2 tiles/s x 0.5 s
    assert abs(r.units[0].vy - 2.0) < 1e-6 and abs(r.units[0].y0 - 16.3) < 1e-6
