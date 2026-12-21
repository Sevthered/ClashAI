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
