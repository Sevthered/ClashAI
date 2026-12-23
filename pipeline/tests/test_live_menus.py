"""menus.screen on real 2026-12-21 frames (rows 960-1200, columns 260-460 kept as fixtures, padded back to 720x1280)."""
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.live.menus import screen

DATA = Path(__file__).parent / "data"


def _frame(name):
    img = np.zeros((1280, 720, 3), np.uint8)
    img[960:1200, 260:460] = np.asarray(Image.open(DATA / f"menus_{name}.png").convert("RGB"))
    return img


def test_three_screens():
    assert screen(_frame("menu")) == "menu"
    assert screen(_frame("result")) == "result"
    assert screen(_frame("battle")) == "other"


def test_wrong_size_is_other():
    assert screen(np.zeros((640, 360, 3), np.uint8)) == "other"


def test_trophy_road_result_has_ok_right_of_play_again():
    from pipeline.live.menus import ok_button
    img = np.zeros((1280, 720, 3), np.uint8)
    img[960:1200, 200:700] = np.asarray(Image.open(DATA / "menus_result_trophy.png").convert("RGB"))
    assert screen(img) == "result"
    x, y = ok_button(img)
    assert 440 <= x * 720 <= 500 and 1150 <= y * 1280 <= 1185


def test_leave_round_popup():
    img = np.zeros((1280, 720, 3), np.uint8)
    img[820:890, 100:620] = np.asarray(Image.open(DATA / "menus_leave_popup.png").convert("RGB"))
    assert screen(img) == "leave_popup"


def _gift():
    """An empty screen with the green header of the gift panels."""
    img = np.zeros((1280, 720, 3), np.uint8)
    img[350:368, 50:670] = np.asarray(Image.open(DATA / "menus_gift_head.png").convert("RGB"))
    return img


def test_gift_pick_and_close_panels():
    img = _gift()
    img[990:1090, 100:620] = np.asarray(Image.open(DATA / "menus_gift_pick.png").convert("RGB"))
    assert screen(img) == "gift_pick"
    img = _gift()
    img[1040:1120, 200:520] = np.asarray(Image.open(DATA / "menus_gift_close.png").convert("RGB"))
    assert screen(img) == "gift_close"


def test_gift_add_to_tree():
    img = _gift()
    img[1040:1120, 200:520] = np.asarray(Image.open(DATA / "menus_gift_tree.png").convert("RGB"))
    assert screen(img) == "gift_add"


def _rows(name):
    """Rows 160-440 at full width (stars and backdrop edges)."""
    img = np.zeros((1280, 720, 3), np.uint8)
    img[160:440] = np.asarray(Image.open(DATA / f"menus_{name}.png").convert("RGB"))
    return img


def test_reward_chest_and_its_reward():
    for name in ("chest1", "chest2", "chest3", "reward2", "reward3"):
        assert screen(_rows(name)) == "chest", name


def test_chest_needs_mirrored_stars_and_matching_edges():
    img = _rows("chest2")
    lone = img.copy()
    lone[:, 360:491] = 0                                # one of the two stars gone
    assert screen(lone) == "other"
    lit = img.copy()
    lit[:, 704:716] = 255                               # not the symmetric reward backdrop
    assert screen(lit) == "other"


def test_chest_tap_misses_every_menu_button():
    from pipeline.live.menus import BATTLE_BOX, CHEST_TAP, OK_BAND
    x, y = CHEST_TAP[0] * 720, CHEST_TAP[1] * 1280
    assert not (BATTLE_BOX[1] <= y <= BATTLE_BOX[3])
    assert y < OK_BAND[1]


def test_result_screen_with_the_clock_still_lit_is_not_a_battle():
    from pipeline.live.menus import frozen_result
    img = np.zeros((1280, 720, 3), np.uint8)
    img[960:1200, 200:700] = np.asarray(Image.open(DATA / "menus_result_trophy.png").convert("RGB"))
    assert frozen_result(img, None)
    assert not frozen_result(img, 5)                    # elixir reads: a battle, whatever is blue down there
    assert not frozen_result(_frame("battle"), None)


def test_a_button_without_its_screen_is_other():
    """Review 2026-12-22 (A7): an offer popup with a button of the right colour in the right place would be pressed."""
    for name in ("gift_close", "gift_tree"):
        img = np.zeros((1280, 720, 3), np.uint8)
        img[1040:1120, 200:520] = np.asarray(Image.open(DATA / f"menus_{name}.png").convert("RGB"))
        assert screen(img) == "other", name
    img = _frame("menu")
    img[1150:] = img[1150:] // 3                          # a popup dims the bottom bar
    assert screen(img) == "other"


def test_nav_gate():
    from pipeline.live.menus import NavGate
    g = NavGate()
    assert g.allow("result", "OK")                         # a run may start on a result screen
    assert g.allow("menu", "Battle") and not g.allow("result", "OK") and not g.allow("gift_add", "Add to tree")
    g.match_started()
    assert not g.allow("result", "OK")
    g.match_over()
    assert g.allow("gift_close", "Close") and g.allow("chest", "open")
    for _ in range(NavGate.CAPS["Close"]):
        g.allow("gift_close", "Close")
    assert g.stopped and not g.allow("result", "OK")
    g.match_started()
    assert g.stopped is None
