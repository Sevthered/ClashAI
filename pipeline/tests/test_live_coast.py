"""LivePolicy.coast: an enemy detection missed for one read is held; two missed reads drop it."""
from types import SimpleNamespace

from pipeline.live.agent import COAST_S, LivePolicy
from pipeline.live.perception import Detection


def _pol():
    pol = LivePolicy.__new__(LivePolicy)        # no checkpoint: coast() uses only .tracks
    pol.tracks = []
    return pol


def _reads(t, units):
    return SimpleNamespace(t_sec=t, units=list(units))


def _det(bab, x_tiles, y_tiles, side=1):
    return Detection(bab, side, x_tiles / 18, y_tiles / 32, 0.9, bab)


def test_one_missed_read_is_held_then_dropped():
    pol = _pol()
    pol.coast(_reads(9.5, [_det("sparky", 3.5, 14.5)]))
    assert pol.coast(_reads(10.0, [_det("sparky", 3.5, 15.0)])) == 0
    r = _reads(10.5, [])
    assert pol.coast(r) == 1
    assert r.units[0].held and r.units[0].bab == "sparky"
    r = _reads(10.0 + COAST_S + 0.25, [])        # second miss: past COAST_S from the last real read
    assert pol.coast(r) == 0 and r.units == []


def test_one_read_junk_is_not_held():
    pol = _pol()
    pol.coast(_reads(10.0, [_det("phoenix_egg", 14.0, 12.0)]))
    r = _reads(10.5, [])
    assert pol.coast(r) == 0 and r.units == []


def test_hits_count_reads_running():
    pol = _pol()
    for k, t in enumerate((10.0, 10.5, 11.0)):
        r = _reads(t, [_det("hog_rider", 3.5, 12.0 + k)])
        pol.coast(r)
        assert r.units[0].hits == k + 1


def test_no_hold_still_counts_hits():
    pol = _pol()
    pol.coast(_reads(10.0, [_det("sparky", 3.5, 15.0)]), hold=False)
    pol.coast(_reads(10.5, [_det("sparky", 3.5, 15.0)]), hold=False)
    r = _reads(11.0, [])
    assert pol.coast(r, hold=False) == 0 and r.units == []


def test_reread_nearby_is_not_duplicated():
    pol = _pol()
    pol.coast(_reads(10.0, [_det("hunter", 3.5, 15.0)]))
    r = _reads(10.5, [_det("hunter", 4.5, 16.0)])
    assert pol.coast(r) == 0 and len(r.units) == 1 and not r.units[0].held


def test_other_name_or_far_does_not_count_as_reread():
    pol = _pol()
    pol.coast(_reads(9.5, [_det("sparky", 3.5, 15.0)]))
    pol.coast(_reads(10.0, [_det("sparky", 3.5, 15.0)]))
    r = _reads(10.5, [_det("hunter", 3.5, 15.0), _det("sparky", 14.0, 15.0)])
    assert pol.coast(r) == 1 and sum(u.held for u in r.units) == 1


def test_my_units_are_never_held():
    pol = _pol()
    pol.coast(_reads(10.0, [_det("knight", 3.5, 20.0, side=0)]))
    r = _reads(10.5, [])
    assert pol.coast(r) == 0 and r.units == []


def test_a_track_survives_the_gap_after_a_play():
    """Review 2026-12-21: the confirm wait after a tap leaves 0.85-2 s between reads, over COAST_S; every track and
    hit count was dropped after every play."""
    pol = _pol()
    pol.coast(_reads(10.0, [_det("hog_rider", 3.5, 14.0)]))
    pol.coast(_reads(10.5, [_det("hog_rider", 3.5, 15.0)]))
    r = _reads(12.3, [_det("hog_rider", 3.5, 17.0)])              # 1.8 s later (an unconfirmed play)
    pol.coast(r)
    assert r.units[0].hits == 3
    r = _reads(14.0, [])                                           # then one missed read: held
    assert pol.coast(r) == 1
    r = _reads(15.0, [])                                           # a second miss: dropped
    assert pol.coast(r) == 0


def test_a_held_unit_walks_on_along_its_velocity():
    """Review 2026-12-21: a held unit kept its position from the last read; after a 2 s gap a Hog sat ~4 tiles back."""
    pol = _pol()
    pol.coast(_reads(10.0, [_det("hog_rider", 3.5, 14.0)]))
    d = _det("hog_rider", 3.5, 15.0)
    d.vx, d.vy = 0.0, 2.0
    pol.coast(_reads(10.5, [d]))
    r = _reads(12.5, [])
    assert pol.coast(r) == 1
    assert abs(r.units[0].y * 32 - 19.0) < 1e-6            # 15 + 2 tiles/s x 2 s
