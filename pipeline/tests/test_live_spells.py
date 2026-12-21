"""pipeline/live/spells.py on synthetic reads (needs the BuildABot game data under models/)."""
from dataclasses import dataclass

import pytest

from pipeline.live import perception as P

if not (P.SRC / "data" / "game_data.json").is_file():
    pytest.skip("BuildABot game data not downloaded (models/buildabot/src)", allow_module_level=True)

from pipeline.live.spells import SpellInference  # noqa: E402


@dataclass
class D:
    bab: str
    side: int
    x: float
    y: float
    score: float = 0.8


def tiles(bab, side, x, y):
    return D(bab, side, x / 18, y / 32)


def run(si, frames):
    out = []
    for t, units, hp in frames:
        out += si.update(t, units, hp)
    return out


def fireball_drop(level=11):
    si = SpellInference()
    return dict(si.tower_dmg["fireball"])[level]


def test_an_isolated_drop_of_fireball_size_is_a_fireball():
    si = SpellInference()
    d = fireball_drop()
    hp = 3052.0
    frames = []
    for k in range(20):
        t = 10.0 + 0.5 * k
        if k == 4:
            hp -= d
        frames.append((t, [], [None, int(hp), 3052]))
    ev = run(si, frames)
    assert len(ev) == 1 and ev[0].signal == "tower" and ev[0].side == 1 and ev[0].spell == "fireball"
    assert ev[0].detail["tower"] == 1 and ev[0].detail["levels"]["fireball"] == 11


def test_repeated_hits_of_the_same_size_are_a_unit_not_a_spell():
    si = SpellInference()
    d = fireball_drop()
    hp, frames = 3052.0, []
    for k in range(30):
        if k in (4, 8, 12, 16):                                      # a unit hitting every 2 s
            hp -= d
        frames.append((10.0 + 0.5 * k, [], [None, int(hp), 3052]))
    assert run(si, frames) == []


def test_a_drop_with_an_enemy_at_the_tower_is_not_claimed():
    si = SpellInference()
    d = fireball_drop()
    hp, frames = 3052.0, []
    for k in range(20):
        if k == 4:
            hp -= d
        frames.append((10.0 + 0.5 * k, [tiles("knight", 1, 4.0, 22.5)] if k in (2, 3) else [], [None, int(hp), 3052]))
    assert run(si, frames) == []


def swarm(t_die, xs, enemy=()):
    frames = []
    for k in range(16):
        t = 20.0 + 0.5 * k
        alive = t < t_die
        units = [tiles("skeleton", 0, x, 16.0) for x in xs] if alive else []
        frames.append((t, units + list(enemy), [None, None, None]))
    return frames


def test_a_swarm_dying_together_with_no_enemy_near_is_a_spell():
    ev = run(SpellInference(), swarm(22.0, [8.0, 8.6, 9.2, 9.8]))
    assert len(ev) == 1 and ev[0].signal == "group" and ev[0].detail["n"] == 4
    assert run(SpellInference(), swarm(22.0, [8.0, 8.8, 9.5])) == []     # three is no longer enough
    assert all(c in ("zap", "arrows", "the_log", "fireball", "rocket", "lightning", "poison", "earthquake",
                     "giant_snowball", "barbarian_barrel", "void", "goblin_curse") for c, _ in ev[0].candidates)


def test_a_swarm_killed_next_to_an_enemy_troop_is_not_a_spell():
    ev = run(SpellInference(), swarm(22.0, [8.0, 8.6, 9.2, 9.8], enemy=[tiles("valkyrie", 1, 9.0, 12.0)]))
    assert ev == []


def test_a_hiding_tesla_is_not_a_death():
    frames = []
    for k in range(16):
        t = 20.0 + 0.5 * k
        units = [tiles("tesla", 0, 9.0, 20.7), tiles("skeleton", 0, 9.5, 20.0)] if t < 22.0 else []
        frames.append((t, units, [None, None, None]))
    assert run(SpellInference(), frames) == []                        # one real death + a hide: not a group


def test_the_snowball_body_is_a_snowball():
    si = SpellInference()
    ev = run(si, [(30.0, [tiles("giant_snowball", 1, 9.0, 18.0)], [None] * 3),
                  (30.5, [tiles("giant_snowball", 1, 9.0, 19.5)], [None] * 3)])
    assert [e.spell for e in ev] == ["giant_snowball"]


def test_reset_lets_tower_spells_fire_again_next_match():
    si = SpellInference()
    d = fireball_drop()
    def match():
        hp, frames = 3052.0, []
        for k in range(20):
            if k == 4:
                hp -= d
            frames.append((10.0 + 0.5 * k, [], [None, int(hp), 3052]))
        return run(si, frames)
    assert len(match()) == 1
    si.reset()
    assert len(match()) == 1                                          # R1: done_drops survived reset before
