"""Unit reader at the princess towers: weak enemy goblins at mine are read, the archer drawn on theirs is not."""
import numpy as np
import pytest

from pipeline.live import perception as PC

pytestmark = pytest.mark.skipif(not (PC.MODELS / "units_tiles.onnx").exists(), reason="BuildABot models absent")


@pytest.fixture(scope="module")
def perc():
    from pipeline.live.agent import XBOW30_BAB
    return PC.Perception(XBOW30_BAB, threads=1)


def read_with(perc, monkeypatch, unit, side, x, y, score, standing=(True,) * 6):
    """One activation of ``score`` for ``unit`` at tile (x, y) from the top-left, offsets 0."""
    real = perc.units_m
    n_ch = real.get_outputs()[0].shape[1]
    sub = 1

    class Fake:
        get_inputs = staticmethod(real.get_inputs)

        def run(self, *_):
            p = np.zeros((1, n_ch, PC.ROWS * sub, PC.COLS * sub), np.float32)
            p[0, 2 * perc.units.index(unit) + side, int(y), int(x)] = score
            return p, np.full((1, 2, PC.ROWS * sub, PC.COLS * sub), 0.5, np.float32)
    monkeypatch.setattr(perc, "units_m", Fake())
    return [(d.bab, d.side) for d in perc.read_units(np.zeros((640, 368, 3), np.uint8), standing)]


@pytest.mark.parametrize("x", [1, 3, 5, 12, 14, 16])     # 3 and 14: inside the tower footprint
def test_weak_enemy_goblin_beside_my_tower_is_read(perc, monkeypatch, x):
    assert read_with(perc, monkeypatch, "goblin", 1, x, 25, 0.25) == [("goblin", 1)]


@pytest.mark.parametrize("unit,side,x,y,score", [
    ("goblin", 1, 5, 25, 0.15),      # under the low threshold too
    ("goblin", 1, 9, 18, 0.25),      # not at a tower
    ("goblin", 1, 5, 6, 0.25),       # the opponent's princess tower
    ("spear_goblin", 1, 5, 25, 0.25),
    ("knight", 1, 5, 25, 0.25),
    ("knight", 1, 3, 25, 0.9),       # the footprint still blocks other ground units
    ("goblin", 1, 3, 6, 0.9),        # and goblins on the opponent's tower
])
def test_other_detections_stay_dropped(perc, monkeypatch, unit, side, x, y, score):
    assert read_with(perc, monkeypatch, unit, side, x, y, score) == []


def test_strong_goblin_elsewhere_still_read(perc, monkeypatch):
    assert read_with(perc, monkeypatch, "goblin", 1, 9, 18, 0.5) == [("goblin", 1)]


GONE_L = (True, True, True, True, False, True)


@pytest.mark.parametrize("unit", ["princess", "skeleton", "wizard", "bat"])
@pytest.mark.parametrize("x", [3, 14])
def test_archer_on_a_standing_enemy_tower_is_no_unit(perc, monkeypatch, unit, x):
    assert read_with(perc, monkeypatch, unit, 1, x, 4, 0.9) == []


@pytest.mark.parametrize("x,y,standing", [
    (3, 4, GONE_L),                  # that tower is down: a unit there is real
    (3, 3, (True,) * 6),             # a tile further back, behind the tower
    (1, 4, (True,) * 6), (5, 4, (True,) * 6),
    (12, 4, (True,) * 6),            # between king and princess
])
def test_enemy_units_around_the_tower_are_still_read(perc, monkeypatch, x, y, standing):
    assert read_with(perc, monkeypatch, "princess", 1, x, y, 0.9, standing) == [("princess", 1)]
