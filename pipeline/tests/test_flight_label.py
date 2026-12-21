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
    from pipeline.live.flight_label import BB_PATH, Landing, king_px, path_start

    class Warp:
        def board_to_frame(self, x, y):
            return x, y
    l = Landing("barb_barrel", 0.0, 0.0, 9.0, 20.0)
    assert path_start(l, Warp(), 18, 32) == (9.0, 20.0 - BB_PATH)
    assert path_start(Landing("barrel", 0.0, 0.0, 9.0, 20.0), Warp()) == king_px(Warp())
    assert king_px(Warp(), 18, 32) == (9.0, 3.0)


def test_increasing_run_ignores_an_early_outlier():
    from pipeline.live.flight_label import increasing_run
    assert increasing_run([0.1, 0.9, 0.2, 0.3, 0.4], lambda v: v) == [0.1, 0.2, 0.3, 0.4]
    assert increasing_run([0.5, 0.5, 0.5, 0.5], lambda v: v) == [0.5]      # standing still is not moving


def test_trail_tip_run_survives_an_outlier(tmp_path):
    """Review 2026-12-21: tips 400, 900 (a unit merged into the trail), 450, 500, 550 kept only 2 boxes."""
    import numpy as np
    from PIL import Image
    from pipeline.live.flight_label import Landing, label_landing_trail

    class Warp:
        def board_to_frame(self, x, y):
            return x, y
    H, W = 1280, 720
    kx, ky = 0.5 * W, 3.0 / 32 * H                       # the king for this warp
    bg = np.full((H, W, 3), (200, 160, 60), np.uint8)    # saturated arena
    def frame(reach, extra=None):
        im = bg.copy()
        for r in range(0, int(reach), 4):                # grey dirt straight down from the king
            im[int(ky + r):int(ky + r) + 4, int(kx) - 3:int(kx) + 3] = (110, 105, 100)
        if extra:
            im[extra[1]:extra[1] + 30, extra[0] - 3:extra[0] + 3] = (110, 105, 100)
            im[int(ky + reach):extra[1], int(kx) - 3:int(kx) + 3] = (110, 105, 100)
        return im
    end_ms = 10_000
    reaches = {-3.0: None, -2.8: None, -2.0: 400, -1.75: 900, -1.5: 450, -1.25: 500, -1.0: 550}
    frames = []
    for t, reach in sorted(reaches.items()):
        name = tmp_path / f"f_{int(end_ms + t * 1000):012d}.jpg"
        img = bg if reach is None else frame(reach)
        Image.fromarray(img).save(name, quality=95)
        frames.append(name)
    for t in (-4.4, -4.0, -3.7):                          # pre-tunnel base
        name = tmp_path / f"f_{int(end_ms + t * 1000):012d}.jpg"
        Image.fromarray(bg).save(name, quality=95); frames.append(name)
    frames.sort()
    land = Landing("miner", end_ms / 1000, 100.0, 9.0, 25.0)
    load = lambda p: np.asarray(Image.open(p).convert("RGB"))
    boxes = label_landing_trail(land, frames, Warp(), load)
    tips = [(b.box[1] + b.box[3]) / 2 - ky for b in boxes]
    assert len(boxes) >= 3 and all(390 <= t <= 570 for t in tips)    # 900 (outlier) skipped
