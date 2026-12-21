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
