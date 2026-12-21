"""flight_label.landings: barrel = goblin first read beside my towers; bridge drops and walkers are not."""
from pipeline.live.flight_label import landings


def _row(t, units):
    return {"t_host": 1000.0 + t, "reads": {"t_sec": t, "units": units}}


def test_barrel_on_tower_found_once():
    rows = [_row(38.5, []), _row(39.0, [["goblin", 1, 3.5, 27.2, 0.6]]),
            _row(39.5, [["goblin", 1, 3.4, 27.0, 0.6], ["goblin", 1, 4.0, 27.3, 0.5]])]
    got = landings(rows)
    assert [(l.kind, l.t_sec) for l in got] == [("barrel", 39.0)]


def test_bridge_spear_goblins_and_walkers_are_not_barrels():
    rows = [_row(10.0, [["spear_goblin", 1, 3.9, 16.7, 0.5], ["spear_goblin", 1, 2.6, 18.1, 0.5]]),
            _row(20.0, [["goblin", 1, 3.5, 21.0, 0.6]]), _row(20.5, [["goblin", 1, 3.5, 23.0, 0.6]]),
            _row(21.0, [["goblin", 1, 3.5, 24.5, 0.6]])]
    assert landings(rows) == []


def test_first_miner_in_my_half():
    rows = [_row(50.0, [["miner", 1, 3.0, 25.0, 0.7]]), _row(50.5, [["miner", 1, 3.1, 25.1, 0.7]])]
    assert [(l.kind, l.t_sec) for l in landings(rows)] == [("miner", 50.0)]


def test_lone_barbarian_is_a_barbarian_barrel():
    rows = [_row(60.0, []), _row(60.5, [["barbarian", 1, 14.5, 19.0, 0.6]]),
            _row(61.0, [["barbarian", 1, 14.5, 19.4, 0.6]])]
    assert [(l.kind, l.t_sec) for l in landings(rows)] == [("barb_barrel", 60.5)]


def test_barbarians_card_and_enemy_half_barbarian_are_not_barrels():
    five = [["barbarian", 1, 3.0 + 0.5 * i, 18.0, 0.6] for i in range(5)]
    rows = [_row(70.0, []), _row(70.5, five[:1]), _row(71.0, five),
            _row(80.0, []), _row(80.5, [["barbarian", 1, 4.0, 9.0, 0.6]])]
    assert landings(rows) == []


def test_barb_barrel_path_starts_above_the_barbarian():
    from pipeline.live.flight_label import BB_ROLL, ENEMY_KING_PX, Landing, path_start

    class Warp:
        def board_to_frame(self, x, y):
            return x, y
    l = Landing("barb_barrel", 0.0, 0.0, 9.0, 20.0)
    assert path_start(l, Warp(), 18, 32) == (9.0, 20.0 - BB_ROLL)
    assert path_start(Landing("barrel", 0.0, 0.0, 9.0, 20.0), Warp()) == ENEMY_KING_PX
