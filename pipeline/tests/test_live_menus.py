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


def test_gift_pick_and_close_panels():
    img = np.zeros((1280, 720, 3), np.uint8)
    img[990:1090, 100:620] = np.asarray(Image.open(DATA / "menus_gift_pick.png").convert("RGB"))
    assert screen(img) == "gift_pick"
    img = np.zeros((1280, 720, 3), np.uint8)
    img[1040:1120, 200:520] = np.asarray(Image.open(DATA / "menus_gift_close.png").convert("RGB"))
    assert screen(img) == "gift_close"


def test_gift_add_to_tree():
    img = np.zeros((1280, 720, 3), np.uint8)
    img[1040:1120, 200:520] = np.asarray(Image.open(DATA / "menus_gift_tree.png").convert("RGB"))
    assert screen(img) == "gift_add"
