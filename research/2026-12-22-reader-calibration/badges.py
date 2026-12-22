"""Enemy level badges (crimson ~18 px square, white digits) on a 720x1280 frame: every enemy unit the game shows has
one, so they are detector-independent ground truth for "an enemy is here". Normalised colour correlation with one
template per level (badge_templates.npz, averaged from recorded frames), scored only where a crimson strip lies under
white digits. ``find(img) -> [(cx, cy, score, level)]`` px."""
from pathlib import Path
import numpy as np

X0, Y0, X1, Y1 = 40, 130, 690, 1010                       # the board
TOWER_BARS = [(120, 200, 235, 236), (485, 200, 600, 236), (285, 130, 435, 240)]
TPL = Path(__file__).with_name("badge_templates.npz")
_T = None


def _sum(m, h, w):
    c = np.pad(m.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]


def find(img: np.ndarray, thr: float = 0.72, templates=None):
    global _T
    if templates is None:
        if _T is None:
            _T = dict(np.load(TPL).items())
        templates = _T
    a = img[Y0:Y1, X0:X1].astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    red = (r >= 85) & (r > 1.8 * g) & (r > 1.15 * b) & (b >= 0.9 * g)
    white = (r >= 195) & (g >= 165) & (b >= 175)
    c = []
    for lv, t in templates.items():
        h, w = t.shape[:2]; k = t.astype(np.float32); k = (k - k.mean((0, 1))).ravel(); k /= np.linalg.norm(k)
        H, W = a.shape[0] - h + 1, a.shape[1] - w + 1
        rb = _sum(red, 5, w)[h - 5:h - 5 + H, :W] / (5 * w); wh = _sum(white, h - 7, w)[2:2 + H, :W] / ((h - 7) * w)
        ys, xs = np.nonzero((rb >= 0.35) & (wh >= 0.15))
        if not len(ys):
            continue
        win = np.lib.stride_tricks.sliding_window_view(a, (h, w), axis=(0, 1))[ys, xs].transpose(0, 2, 3, 1)
        win = (win - win.mean((1, 2), keepdims=True)).reshape(len(ys), -1)
        s = win @ k / np.maximum(np.linalg.norm(win, axis=1), 1)
        c += [(float(v), x + w / 2 + X0, y + h / 2 + Y0, lv) for v, y, x in zip(s, ys, xs) if v >= thr]
    out = []
    for s, cx, cy, lv in sorted(c, reverse=True):
        if any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in TOWER_BARS):
            continue
        if all(abs(cx - p[0]) > 9 or abs(cy - p[1]) > 9 for p in out):
            out.append((cx, cy, s, lv))
    return out
