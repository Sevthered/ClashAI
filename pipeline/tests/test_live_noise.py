"""pipeline.live_noise: rates, identity, determinism, what it must not touch."""
import numpy as np
import pytest

from pipeline import vocab
from pipeline.live_noise import LiveNoise, apply_live_noise, parse_live_noise
from pipeline.obs_contract import BoardState, Tower, Unit


def _board(n_mine=3, n_enemy=3):
    units = tuple(Unit(10 + i, 0, 0.3, 0.7, 0.4, None, None, 1.0, 0) for i in range(n_mine)) + \
        tuple(Unit(20 + i, 1, 0.6, 0.3, 0.5, None, None, 1.0, 0) for i in range(n_enemy))
    towers = tuple(Tower(s, k, l, 0.8, True) for s in (0, 1) for k, l in (("king", None), ("princess", "L"),
                                                                          ("princess", "R")))
    return BoardState("sim", 60.0, "tick", False, False, 5.0, True, 4.0, (1, 2, 3, 4), 5, towers, units, (), ())


def test_parse():
    assert parse_live_noise("none") == LiveNoise() and parse_live_noise("") == LiveNoise()
    assert parse_live_noise("recall=0.6,junk=0.35,pos=0.45,team=0.15,hp") == \
        LiveNoise(recall=0.6, junk=0.35, pos=0.45, team=0.15, hp=True)
    for bad in ("recall=1.5", "team=-0.1", "foo=1", "hp=1", "junk=-1"):
        with pytest.raises(ValueError):
            parse_live_noise(bad)


def test_inactive_is_identity():
    bs = _board()
    assert apply_live_noise(bs, np.random.default_rng(0), LiveNoise()) is bs


def test_recall_rate():
    bs, rng, n = _board(), np.random.default_rng(1), LiveNoise(recall=0.6)
    kept = np.mean([len(apply_live_noise(bs, rng, n).units) for _ in range(5000)]) / len(bs.units)
    assert abs(kept - 0.6) < 0.02


def test_junk_rate_is_enemy_troops_and_scales_with_enemies():
    bs, rng, n = _board(n_enemy=2), np.random.default_rng(2), LiveNoise(junk=0.35)
    extra = []
    for _ in range(5000):
        v = apply_live_noise(bs, rng, n)
        new = v.units[len(bs.units):]
        assert all(u.side == 1 and vocab.kind_of(u.cls) == "troop" for u in new)
        extra.append(len(new))
    assert abs(np.mean(extra) - 0.35 * 2) < 0.04


def test_team_and_hp_and_pos():
    bs, rng = _board(), np.random.default_rng(3)
    flips = []
    for _ in range(4000):
        v = apply_live_noise(bs, rng, LiveNoise(team=0.15, hp=True))
        flips.append(np.mean([a.side != b.side for a, b in zip(bs.units, v.units)]))
        assert all(u.hp_frac == 1.0 for u in v.units)
    assert abs(np.mean(flips) - 0.15) < 0.01
    dx = [(apply_live_noise(bs, rng, LiveNoise(pos=0.45)).units[0].x - 0.3) * 18 for _ in range(4000)]
    assert abs(np.std(dx) - 0.45) < 0.03


def test_deterministic_and_untouched_fields():
    bs, n = _board(), LiveNoise(recall=0.6, junk=0.35, pos=0.45, team=0.15, hp=True)
    a = apply_live_noise(bs, np.random.default_rng(7), n)
    b = apply_live_noise(bs, np.random.default_rng(7), n)
    assert a == b
    assert a.towers == bs.towers and a.spells == bs.spells and a.my_elixir == bs.my_elixir \
        and a.opp_elixir == bs.opp_elixir and a.my_hand == bs.my_hand and a.t_sec == bs.t_sec


# ---- realistic-noise keys (side / coast / junk_mode); all opt-in -------------------------------------------------
import copy  # noqa: E402
from dataclasses import replace as _dc_replace  # noqa: E402


def _ref_apply_v1(bs, rng, n):
    """apply_live_noise as of db46350, frozen here verbatim: an old spec must reproduce it bit for bit."""
    import pipeline.live_noise as L
    if not (n.recall < 1.0 or n.junk > 0 or n.pos > 0 or n.team > 0 or n.hp):
        return bs
    out = []
    for u in bs.units:
        if n.recall < 1.0 and rng.random() >= n.recall:
            continue
        x, y, side = u.x, u.y, u.side
        if n.pos > 0:
            x = float(np.clip(x + rng.normal(0.0, n.pos) / L.TILES_X, 0.0, 1.0))
            y = float(np.clip(y + rng.normal(0.0, n.pos) / L.TILES_Y, 0.0, 1.0))
        if n.team > 0 and side in (0, 1) and rng.random() < n.team:
            side = 1 - side
        out.append(_dc_replace(u, x=x, y=y, side=side, hp_frac=1.0 if n.hp else u.hp_frac))
    if n.junk > 0:
        enemies = [u for u in bs.units if u.side == 1]
        k = int(rng.poisson(n.junk * len(enemies))) if enemies else int(rng.poisson(n.junk))
        troops = L._troop_classes()
        for _ in range(k):
            cls = int(troops[rng.integers(len(troops))])
            if bs.units:
                src = bs.units[int(rng.integers(len(bs.units)))]
                x = float(np.clip(src.x + rng.normal(0.0, L.JUNK_NEAR_TILES) / L.TILES_X, 0.0, 1.0))
                y = float(np.clip(src.y + rng.normal(0.0, L.JUNK_NEAR_TILES) / L.TILES_Y, 0.0, 1.0))
            else:
                x, y = float(rng.random()), float(rng.random())
            out.append(Unit(cls, 1, x, y, 1.0, None, None, 1.0, 0))
    return _dc_replace(bs, units=tuple(out))


def _at(bs, t):
    return _dc_replace(bs, t_sec=float(t))


OLD_SPECS = ("recall=0.6", "junk=0.35", "pos=0.45", "team=0.15", "hp", "recall=0.6,junk=0.35,pos=0.45,team=0.15,hp",
             "recall=0.75,junk=0.2,team=0.05")


def test_old_specs_bit_identical_to_v1():
    """Every pre-existing spec (and the explicit defaults of the new keys) gives exactly the db46350 output for a
    fixed seed, over a sequence of reads on one rng, empty / one-sided boards included."""
    boards = [_board(), _board(0, 0), _board(3, 0), _board(0, 2), _board(1, 4)]
    for spec in OLD_SPECS:
        for explicit in ("", ",side=both,coast=0,junk_mode=anywhere"):
            n = parse_live_noise(spec + explicit)
            for seed in range(5):
                r_new, r_old = np.random.default_rng(seed), np.random.default_rng(seed)
                for i in range(40):
                    bs = _at(boards[i % len(boards)], 60.0 + i * 0.5)
                    assert apply_live_noise(bs, r_new, n) == _ref_apply_v1(bs, r_old, n), (spec, explicit, seed, i)
                assert r_new.bit_generator.state == r_old.bit_generator.state


def test_parse_new_keys():
    assert parse_live_noise("side=enemy,coast=1,junk_mode=near_enemy") == \
        LiveNoise(side="enemy", coast=1, junk_mode="near_enemy")
    assert parse_live_noise("side=both,coast=0,junk_mode=anywhere") == LiveNoise()
    for bad in ("side=mine", "side", "coast=-1", "coast=1.5", "coast", "junk_mode=far", "junk_mode"):
        with pytest.raises(ValueError):
            parse_live_noise(bad)
    assert not LiveNoise(side="enemy", junk_mode="near_enemy").active    # keys that only shape other noise
    assert LiveNoise(coast=1).active


def test_side_enemy_leaves_my_units_alone():
    bs, rng = _board(n_mine=3, n_enemy=3), np.random.default_rng(4)
    n = parse_live_noise("side=enemy,recall=0.6,pos=0.45,team=0.15")
    kept = []
    for _ in range(4000):
        v = apply_live_noise(bs, rng, n)
        mine = [u for u in v.units if u.cls < 20]
        assert tuple(mine) == bs.units[:3]                      # every own unit, exactly as it was
        kept.append(sum(1 for u in v.units if u.cls >= 20))
    assert abs(np.mean(kept) / 3 - 0.6) < 0.02


def test_side_enemy_hp_still_applies_to_all():
    v = apply_live_noise(_board(), np.random.default_rng(0), parse_live_noise("side=enemy,hp"))
    assert all(u.hp_frac == 1.0 for u in v.units)              # the live agent feeds 1.0 for every unit


def test_junk_near_enemy():
    n = parse_live_noise("junk=0.35,junk_mode=near_enemy")
    rng = np.random.default_rng(5)
    for empty in (_board(0, 0), _board(3, 0)):                  # no enemy on the board: no junk at all
        for _ in range(500):
            assert apply_live_noise(empty, rng, n).units == empty.units
    bs = _board(n_mine=3, n_enemy=2)
    extra = []
    for _ in range(5000):
        new = apply_live_noise(bs, rng, n).units[len(bs.units):]
        for u in new:                                           # beside an enemy (0.6, 0.3), not one of mine (0.3, 0.7)
            assert u.side == 1 and np.hypot((u.x - 0.6) * 18, (u.y - 0.3) * 32) < 6.0
        extra.append(len(new))
    assert abs(np.mean(extra) - 0.35 * 2) < 0.04


def _enemy(cls, x, y):
    return Unit(cls, 1, x, y, 0.5, None, None, 1.0, 0)


def _reads(n, boards, t0=10.0):
    rng = np.random.default_rng(0)
    return [apply_live_noise(_at(b, t0 + 0.5 * i), rng, n) for i, b in enumerate(boards)]


def test_coast_holds_a_confirmed_enemy_for_k_missed_reads():
    e, m = _enemy(30, 0.5, 0.4), Unit(11, 0, 0.3, 0.7, 0.4, None, None, 1.0, 0)
    with_e, without = _board(0, 0), _board(0, 0)
    with_e, without = _dc_replace(with_e, units=(m, e)), _dc_replace(without, units=())
    for k in (1, 2):
        out = _reads(LiveNoise(coast=k), [with_e, with_e] + [without] * 4)
        seen = [sum(1 for u in v.units if u.cls == 30) for v in out]
        assert seen == [1, 1] + [1] * k + [0] * (4 - k), (k, seen)
        assert all(u == e for v in out[2:2 + k] for u in v.units)   # held at its last read position, as read
        assert all(u.cls != 11 for v in out[2:] for u in v.units)  # my units are never held
    once = _reads(LiveNoise(coast=2), [with_e, without, without])  # seen on one read only (junk-like): not held
    assert [len([u for u in v.units if u.cls == 30]) for v in once] == [1, 0, 0]


def test_coast_hit_chain_like_live_and_other_units_are_other_tracks():
    e = _enemy(30, 0.5, 0.4)
    b = lambda *us: _dc_replace(_board(0, 0), units=tuple(us))
    out = _reads(LiveNoise(coast=1), [b(e), b(e), b(), b(e), b(), b()])
    # live agent.coast: a held track never counts as a hit, so the re-read after a hold starts at 1 hit again and
    # is not held on the next miss
    assert [len(v.units) for v in out] == [1, 1, 1, 1, 0, 0]
    far = _enemy(30, 0.5, 0.4 + 5 / 32)                         # 5 tiles away: a different unit, the old one is held
    other = _enemy(31, 0.5, 0.4)                                # same place, other class: also a different unit
    for d in (far, other):
        out = _reads(LiveNoise(coast=1), [b(e), b(e), b(d)])
        assert sorted(u.cls for u in out[2].units) == sorted([30, d.cls]), d


def test_coast_state_is_per_match_and_fork_safe():
    e = _enemy(30, 0.5, 0.4)
    b = lambda *us: _dc_replace(_board(0, 0), units=tuple(us))
    n, rng = LiveNoise(coast=1), np.random.default_rng(0)
    apply_live_noise(_at(b(e), 10.0), rng, n)
    apply_live_noise(_at(b(e), 10.5), rng, n)
    fork = copy.deepcopy(n)                                      # search_s0 fork_into deep-copies the side
    assert len(apply_live_noise(_at(b(), 11.0), rng, fork).units) == 1
    assert len(apply_live_noise(_at(b(), 11.0), rng, n).units) == 1    # the fork's read did not advance ours
    n2 = LiveNoise(coast=1)
    apply_live_noise(_at(b(e), 10.0), rng, n2)
    apply_live_noise(_at(b(e), 10.5), rng, n2)
    assert apply_live_noise(_at(b(), 0.0), rng, n2).units == ()      # time went back: a new match, memory cleared
    assert parse_live_noise("coast=1") is not parse_live_noise("coast=1")   # e1_eval parses one per side per match


def test_coast_same_frame_twice_is_one_read():
    e = _enemy(30, 0.5, 0.4)
    b = lambda *us: _dc_replace(_board(0, 0), units=tuple(us))
    n, rng = LiveNoise(coast=1), np.random.default_rng(0)
    apply_live_noise(_at(b(e), 10.0), rng, n)
    apply_live_noise(_at(b(e), 10.5), rng, n)
    a1 = apply_live_noise(_at(b(), 11.0), rng, n)
    a2 = apply_live_noise(_at(b(), 11.0), rng, n)              # prepare() again on the same tick: same answer
    assert a1.units == a2.units and len(a1.units) == 1
    assert apply_live_noise(_at(b(), 11.5), rng, n).units == ()      # still only one missed read used up


def test_coast_raises_effective_recall_like_live():
    bs = _dc_replace(_board(0, 0), units=(_enemy(30, 0.5, 0.4),))
    rng = np.random.default_rng(9)
    vis = {}
    for k in (0, 1):
        n = LiveNoise(recall=0.75, coast=k)
        vis[k] = np.mean([len(apply_live_noise(_at(bs, 0.5 * i), rng, n).units) for i in range(20000)])
    assert abs(vis[0] - 0.75) < 0.015
    # a miss is held iff the two reads before it were real reads: 0.75 + 0.25 * 0.75 * 0.75 (approx, chain effects)
    assert vis[1] > 0.85


# ---- calibrated keys (persist / crowd / name), 2026-12-22 --------------------------------------------------------
def _alone(cls=30):
    return _dc_replace(_board(0, 0), units=(_enemy(cls, 0.5, 0.4),))


def test_parse_calibrated_keys():
    from pipeline.live_noise import CALIBRATED
    n = parse_live_noise(CALIBRATED)
    assert (n.recall, n.persist, n.name, n.crowd, n.side) == (0.61, 0.3, 0.2, True, "enemy")
    for bad in ("persist=1.2", "name=-0.1", "crowd=1"):
        with pytest.raises(ValueError):
            parse_live_noise(bad)


def test_persist_keeps_the_rate_and_makes_misses_stick():
    rng, n = np.random.default_rng(1), parse_live_noise("recall=0.65,persist=0.22")
    miss = np.array([not apply_live_noise(_at(_alone(), 0.5 * i), rng, n).units for i in range(20000)])
    assert abs(miss.mean() - 0.35) < 0.015
    assert abs(miss[1:][miss[:-1]].mean() - (0.35 + 0.65 * 0.22)) < 0.02
    assert abs(miss[1:][~miss[:-1]].mean() - 0.35 * 0.78) < 0.02


def test_name_rate_never_the_true_class_and_sticky():
    rng, n = np.random.default_rng(2), parse_live_noise("name=0.25,persist=0.5")
    true = vocab.unit_id("bats")                                   # itself in the wrong-name table
    cls = np.array([apply_live_noise(_at(_alone(true), 0.5 * i), rng, n).units[0].cls for i in range(12000)])
    wrong = cls != true
    assert abs(wrong.mean() - 0.25) < 0.02
    both = wrong[1:] & wrong[:-1]
    assert (cls[1:][both] == cls[:-1][both]).all()                 # a name that sticks is the same wrong name


def test_crowd_reads_groups_less():
    one, pack = _alone(), _dc_replace(_board(0, 0), units=tuple(_enemy(30, 0.5 + i / 180, 0.4) for i in range(8)))
    seen = {}
    for k, b in (("one", one), ("pack", pack)):
        rng, n = np.random.default_rng(3), parse_live_noise("recall=0.65,crowd")
        seen[k] = np.mean([len(apply_live_noise(_at(b, 0.5 * i), rng, n).units) / len(b.units) for i in range(5000)])
    assert abs(seen["one"] - 0.65 * 1.125) < 0.02 and abs(seen["pack"] - 0.65 * 0.644) < 0.02


def test_calibrated_spec_leaves_my_units_and_forks_alone():
    from pipeline.live_noise import CALIBRATED
    n, rng, bs = parse_live_noise(CALIBRATED), np.random.default_rng(4), _board()
    for i in range(300):
        v = apply_live_noise(_at(bs, 0.5 * i), rng, n)
        assert [(u.cls, u.x, u.y) for u in v.units[:3]] == [(u.cls, u.x, u.y) for u in bs.units[:3]]
    fork = copy.deepcopy(n)
    before = copy.deepcopy(n._rd["after"])
    apply_live_noise(_at(bs, 1000.0), rng, fork)
    assert n._rd["after"] == before
