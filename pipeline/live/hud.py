"""Minimal in-match HUD reads from a frame: "is this a match?" and own elixir.

Colour probes, no model. Every position and colour is in the device profile's ``hud:`` block,
frame-normalised, so the reader works at any stream size of the profile's aspect.

* in_match -- the card tray's top band is one solid blue across the screen AND the elixir bar row is
  made only of bar colours (fill or empty). The home screen, the Cards tab and the shop fail both.
* elixir   -- how far the fill reaches along the bar: (rightmost fill column - bar zero) / px per elixir.
  Continuous (the bar fills smoothly between pips), so 7.6 means 7 pips and most of the eighth.
  Fill and empty are colour FAMILIES, not exact colours: the full bar runs a light shimmer, and the dark
  pip dividers interrupt the fill, which is why the end is the rightmost fill column, not the first gap.
  Below about 1.2 elixir the fill sits under the drop icon and digits, left of the scan: such a bar
  reads as about 1.2 (a floor, not a measurement).

* slot_empty -- a hand slot shows the dark-blue placeholder: after a card is played its slot stays empty
  for about a second before the next card slides in. Mean colour of the slot crop, measured 2026-12-20:
  empty (5,67,140), every card seen averaged red >= 100.

These are the smoke test's needs, not the policy's ``LiveReads``: no hand classification, timer or
tower HP yet.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np


@dataclass(frozen=True)
class HudRead:
    in_match: bool
    elixir: Optional[float]      # None when not in a match
    tray_score: float            # fraction of the tray band matching the tray colour
    bar_score: float             # fraction of the bar row that is fill or empty colour


def _near(px: np.ndarray, rgb, tol: float) -> np.ndarray:
    return np.abs(px.astype(np.int16) - np.asarray(rgb, np.int16)).max(axis=-1) <= tol


def is_fill(px: np.ndarray) -> np.ndarray:
    """Elixir magenta in every shade the bar shows: (240,137,244) highlight, (190,29,197) body,
    the shimmer and the darker pip dividers inside the fill."""
    r, g, b = (px[..., i].astype(np.int16) for i in range(3))
    return (r >= 120) & (b >= 120) & (g <= r - 50) & (np.abs(r - b) <= 50)


def is_empty(px: np.ndarray) -> np.ndarray:
    """The bar's unfilled dark blue, (4,50,118) and its dividers -- not the tray's lighter (12,132,220)."""
    r, g, b = (px[..., i].astype(np.int16) for i in range(3))
    return (r <= 40) & (g <= 90) & (b >= 70) & (b >= g + 40)


class HudReader:
    def __init__(self, hud: Mapping[str, Any], *, tol: float = 40.0, min_tray: float = 0.6,
                 min_bar: float = 0.85):
        # min_tray is loose on purpose: an evolution card's badge sits on the tray band and covers about
        # a fifth of it (measured 0.84 in a live match, 2026-12-20); non-match screens score <= 0.01.
        self.tray = hud["tray"]
        self.bar = hud["elixir_bar"]
        self.tol, self.min_tray, self.min_bar = tol, min_tray, min_bar

    @staticmethod
    def _band(img: np.ndarray, y: float, x0: float, x1: float) -> np.ndarray:
        """3-row band at frame-normalised y between x0 and x1, as (rows, cols, 3)."""
        h, w = img.shape[:2]
        yc = int(round(y * (h - 1)))
        rows = img[max(yc - 1, 0):min(yc + 2, h), int(round(x0 * w)):int(round(x1 * w))]
        return rows[..., :3]

    def read(self, img: np.ndarray) -> HudRead:
        if img.ndim != 3 or img.shape[2] < 3:
            raise ValueError("HudReader needs an RGB frame")
        t = self._band(img, self.tray["y"], *self.tray["x"])
        tray_score = float(_near(t, self.tray["rgb"], self.tol).mean())

        b = self.bar
        band = self._band(img, b["y"], *b["scan_x"])
        fill = is_fill(band)
        empty = is_empty(band)
        bar_score = float((fill | empty).mean())
        in_match = tray_score >= self.min_tray and bar_score >= self.min_bar
        if not in_match:
            return HudRead(False, None, tray_score, bar_score)

        col_fill = fill.mean(axis=0) > 0.5                 # per column, majority of the 3 rows
        w = img.shape[1]
        x_first = int(round(b["scan_x"][0] * w))
        cols = np.flatnonzero(col_fill)
        if len(cols) == 0:                                  # less elixir than the scan start
            fill_end = b["scan_x"][0]
        else:
            fill_end = (x_first + cols[-1] + 1) / w         # frame-normalised x just past the last fill
        elixir = (fill_end - b["start_x"]) / b["per_elixir"]
        return HudRead(True, float(min(max(elixir, 0.0), 10.0)), tray_score, bar_score)

    @staticmethod
    def slot_crop(img: np.ndarray, slot_xy: tuple[float, float], half=(0.06, 0.035)) -> np.ndarray:
        h, w = img.shape[:2]
        x, y = slot_xy
        return img[int((y - half[1]) * h):int((y + half[1]) * h), int((x - half[0]) * w):int((x + half[0]) * w)]

    def slot_empty(self, img: np.ndarray, slot_xy: tuple[float, float]) -> bool:
        r, g, b = self.slot_crop(img, slot_xy)[..., :3].reshape(-1, 3).astype(float).mean(axis=0)
        return bool(r <= 40 and b >= 100 and b >= g + 40)
