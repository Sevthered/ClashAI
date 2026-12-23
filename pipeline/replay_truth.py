"""Which boards of a re-simulated replay can be true (research/2026-12-22-full-review/reports/data.md).

A re-simulation drifts from the real match, but the record keeps facts of the real one: its length, final crowns and final
tower HP, and every real play. ``Truth(rec)`` finds the first tick at which the simulated board CONTRADICTS them:

* more princess towers of a side down than ever fell (a match that went to overtime: than the smaller final count, since
  both sides were level at 3:00 and the next tower ended it), or fewer than that in overtime;
* a tower's HP more than ``HP_SLACK`` below its real final HP (towers never heal);
* a troop deployed in the pocket of a princess tower that still stands in the simulation (the real one had fallen).

``keep(ticks, down)``: rows before that tick, and rows with a tower down only where the fall itself is supported: the
match ended with the right crowns and tower HP, or the overtime count is exact, or an earlier pocket deploy proves it.
``impossible(...)`` re-checks finished rows (tower columns) against the same facts, for the build's own test.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

TICKS = 20.0
REGULATION_S, OVERTIME_MIN_S = 180.0, 185.0     # a match longer than this went to overtime
HP_SLACK, MAE_OK = 150.0, 600.0
POCKET_Y, LANE_CLEAR = 14.5, 1.6                # tiles: past the river, and off the centre column between the lanes
# cards that may be placed on the enemy half (or jump there) with both towers standing: no proof of a pocket
ANYWHERE = frozenset("""fireball the-log arrows zap rocket lightning poison freeze giant-snowball barbarian-barrel earthquake
tornado rage clone void goblin-barrel graveyard miner goblin-drill royal-delivery goblin-curse mirror vines heal-spirit
wall-breakers electro-spirit fire-spirit ice-spirit boss-bandit mega-knight skeleton-barrel""".split())


class Truth:
    def __init__(self, rec: dict[str, Any]):
        from .dataset_gen import card_key
        from .replay_resim import agreement
        exp = rec["expected"]
        hp = [exp["tower_hp_by_side"][str(s)] for s in (0, 1)]
        self.known = all(hp) and exp.get("seconds") is not None
        if not self.known:
            return
        self.final = np.array([[h["princess0"], h["princess1"]] for h in hp], float)       # [side, 0 | 1]
        self.king = np.array([h["king"] for h in hp], float)
        fell = (self.final <= 0).sum(1)
        self.overtime = float(exp["seconds"]) > OVERTIME_MIN_S
        self.level = int(fell.min())                             # towers down on EACH side all through overtime
        self.cap = np.array([self.level] * 2) if self.overtime else fell
        # princess0 is the left tower in engine x for data_i 0, the right one for 1 -- only when both stand at the end
        di = exp.get("data_i")
        self.by_lane = [None if di not in (0, 1) or f else (self.final[s] if di == 0 else self.final[s][::-1])
                        for s, f in enumerate(fell)]
        a = agreement(rec)
        self.right_end = bool(a["crowns_same"]) and a["tower_hp_mae"] is not None and a["tower_hp_mae"] <= MAE_OK
        self.proof = np.full((2, 2), np.inf)                     # [side of the tower, engine lane]: proven down from here
        for e in rec["log"]:
            x, y = float(e["x"]) / 1000.0, float(e["y"]) / 1000.0
            mine = 32.0 - y if int(e["side"]) == 0 else y        # rows from the top in the player's own frame
            if e.get("accepted") and mine < POCKET_Y and abs(x - 9.0) > LANE_CLEAR and card_key(e["card"]) not in ANYWHERE:
                k = (1 - int(e["side"]), int(x > 9.0))
                self.proof[k] = min(self.proof[k], int(e["tick"]))
        self.first_false = self._first_false(rec)

    def _first_false(self, rec: dict) -> float:
        for f in sorted(list(rec["frames"]) + list(rec["play_frames"]), key=lambda f: int(f["tick"])):
            t = int(f["tick"])
            hp, king = np.zeros((2, 2)), np.zeros(2)
            for side, kind, lane, _, _, h, _ in f["towers"]:
                if kind == "king":
                    king[int(side)] = max(0, h)
                else:
                    hp[int(side), 0 if lane == "L" else 1] = max(0, h)
            if self.false_board(t, hp, king) or bool(((self.proof < t) & (hp > 0)).any()):
                return t
        return np.inf

    def false_board(self, t: float, hp: np.ndarray, king: Optional[np.ndarray] = None) -> bool:
        """``hp``: [side, engine lane] princess HP on the simulated board at tick ``t``."""
        down = (hp <= 0).sum(1)
        if (down > self.cap).any() or (self.overtime and t >= REGULATION_S * TICKS and (down < self.level).any()):
            return True
        for s in (0, 1):
            low = (self.by_lane[s] - hp[s] if self.by_lane[s] is not None else np.sort(self.final[s]) - np.sort(hp[s]))
            if low.max() > HP_SLACK or (king is not None and self.king[s] - king[s] > HP_SLACK):
                return True
        return False

    def keep(self, ticks: np.ndarray, down: np.ndarray) -> np.ndarray:
        """``down``: bool [n, 2 sides, 2 engine lanes], the towers down on each row's board -> which rows to keep."""
        ticks, down = np.asarray(ticks, float), np.asarray(down, bool)
        if not self.known:
            return np.zeros(len(ticks), bool)
        exact = self.overtime & (ticks >= REGULATION_S * TICKS) & (down.sum(2) == self.level).all(1)
        proven = (~down | (self.proof[None] <= ticks[:, None, None])).all((1, 2))
        return (ticks < self.first_false) & (~down.any((1, 2)) | self.right_end | exact | proven)


def rows_down(sc: np.ndarray, side: np.ndarray) -> np.ndarray:
    """Tower-down flags [n, 2 sides, 2 engine lanes] from the rows' tower columns (my frame: my K, L, R, enemy K, L, R)."""
    dead = np.asarray(sc)[:, 64:70] <= 0.5
    mine, theirs, side = dead[:, 1:3], dead[:, 4:6], np.asarray(side).astype(int)
    blue = np.where((side == 0)[:, None], mine, theirs[:, ::-1])        # side 1 sees the board turned round: lanes swap
    red = np.where((side == 0)[:, None], theirs, mine[:, ::-1])
    return np.stack([blue, red], 1)


def impossible(sc: np.ndarray, side: np.ndarray, tick: np.ndarray, cap: np.ndarray, level: np.ndarray,
               overtime: np.ndarray) -> np.ndarray:
    """Rows whose tower count cannot be: per-row facts ``cap`` [n, 2], ``level`` [n], ``overtime`` [n]."""
    down = rows_down(sc, side).sum(2)
    late = np.asarray(overtime, bool) & (np.asarray(tick) >= REGULATION_S * TICKS)
    return (down > np.asarray(cap)).any(1) | (late & (down < np.asarray(level)[:, None]).any(1))
