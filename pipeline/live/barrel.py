"""Goblin Barrel in flight -> where it lands -> the answer (research/2026-12-21-barrel-miner/PLAN.md, S3).

``BarrelWatch.update(t, frame)`` runs ``flight_det`` (barrel_v1) on the frame and keeps detections that move AWAY from
the enemy king tower along one line. Two such detections within ``PAIR_S`` confirm a barrel; the tower of mine
closest to the line from the king through the latest detection is the target (barrels are aimed at towers: every
auto18 landing was beside a princess tower). The answer is cast at once: tap-to-live is 1.2-1.9 s (matches 14-15)
and a barrel is visible ~2-2.6 s before its goblins are read, so a cast now goes live as they land. The Log goes
LOG_BEHIND tiles behind the tower's front (it rolls toward the enemy, through the goblins); an Electro Spirit
goes in front of the tower.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

MODEL = Path(__file__).resolve().parents[2] / "models" / "flight" / "barrel_v1" / "model.pt"
THR = 0.6
KING_PX = np.array([359.0, 234.0])
# my towers: (name, frame px centre, tile x) -- mi9se_720x1280 through the device warp
# (princess towers only: a Log behind the King tower does not fit the board, and King-tower barrels are rare)
MY_TOWERS = (("L", np.array([179.0, 825.0]), 3.5), ("R", np.array([538.0, 825.0]), 14.5))
PAIR_S, ANGLE_TOL_DEG, MAX_LINE_PX, MIN_STEP_PX = 1.2, 20.0, 90.0, 20.0
LOG_Y, SPIRIT_Y = 28.5, 23.5            # tiles from the top: behind the princess tower / in front of it
DONE_S = 4.0                             # one answer per barrel; a new barrel needs this long after


@dataclass
class BarrelThreat:
    tower: str
    x: float                             # tiles: the target tower's x
    t_seen: float


@dataclass
class BarrelWatch:
    model_path: Path = MODEL
    dets: list = field(default_factory=list)      # (t, frame px np.array, score)
    answered_t: Optional[float] = None
    _model: object = None

    def reset(self) -> None:
        self.dets, self.answered_t = [], None

    def _detect(self, frame: np.ndarray) -> list:
        import torch
        from pipeline.flight_det import make_model, peaks, to_input
        if self._model is None:
            m = make_model()
            m.load_state_dict(torch.load(self.model_path, map_location="cpu"))
            m.eval()
            self._model = m
        with torch.no_grad():
            hm = torch.sigmoid(self._model(torch.from_numpy(to_input(frame)[None])))[0, 0].numpy()
        return peaks(hm, THR)

    def update(self, t: float, frame: np.ndarray) -> Optional[BarrelThreat]:
        found = self._detect(frame) if frame is not None and frame.shape[:2] == (1280, 720) else []
        return self.update_dets(t, [(np.array([x, y]), s) for x, y, s in found])

    def update_dets(self, t: float, found: list) -> Optional[BarrelThreat]:
        """``found``: [(frame px np.array, score)] on this read -> a confirmed, unanswered barrel's target, or None."""
        self.dets = [d for d in self.dets if t - d[0] <= PAIR_S]
        best = None
        for p, s in found:
            v = p - KING_PX
            if v[1] <= 0:                                  # above the king: not a barrel from it
                continue
            for t0, q, _ in self.dets:
                w = q - KING_PX
                if t0 >= t or np.linalg.norm(v) - np.linalg.norm(w) < MIN_STEP_PX:
                    continue                               # must move away from the king
                cosang = float(v @ w / (np.linalg.norm(v) * np.linalg.norm(w)))
                if cosang < np.cos(np.radians(ANGLE_TOL_DEG)):
                    continue
                u = v / np.linalg.norm(v)
                cands = []
                for name, c, tx in MY_TOWERS:
                    r = c - KING_PX
                    along = float(r @ u)
                    perp = float(np.linalg.norm(r - along * u))
                    if along > np.linalg.norm(v) and perp <= MAX_LINE_PX:
                        cands.append((perp, name, tx))
                if cands:
                    perp, name, tx = min(cands)
                    best = BarrelThreat(name, tx, t)
        for p, s in found:
            self.dets.append((t, p, s))
        if best is None or (self.answered_t is not None and t - self.answered_t < DONE_S):
            return None
        return best

    def answered(self, t: float) -> None:
        self.answered_t = t
        self.dets = []


def answer_spot(card: str, th: BarrelThreat) -> tuple[float, float]:
    """Tiles (x, y) to cast ``card`` (the_log | electro_spirit) against a barrel at ``th``'s tower."""
    return th.x, (LOG_Y if card == "the_log" else SPIRIT_Y)
