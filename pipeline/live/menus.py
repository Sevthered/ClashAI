"""Auto-queue between matches (official client, 720x1280 stream): the result screen's OK, then the main menu's Battle.

Screens are told apart by two colour patches measured on 2026-12-21 frames (fractions of matching pixels):
  * Battle button, box (270, 975)-(450, 1035): solid yellow (255, 187, 0) -> 0.56 on the main menu, ~0 in a battle
    and on the result screen.
  * OK button, box (320, 1150)-(400, 1185): blue (78, 175, 255) -> 0.56 on the result screen, 0 elsewhere.
Anything else (matchmaking, loading, a reward popup, another app) is 'other': no tap. The Battle button starts
whatever mode the operator selected on the menu.
"""
from __future__ import annotations

import numpy as np

BATTLE_BOX, BATTLE_TAP = (270, 975, 450, 1035), (360 / 720, 1004 / 1280)
OK_BOX, OK_TAP = (320, 1150, 400, 1185), (360 / 720, 1168 / 1280)
MIN_FRAC = 0.3


def _frac(img: np.ndarray, box, test) -> float:
    x0, y0, x1, y1 = box
    p = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.int32)
    return float(test(p).mean()) if p.size else 0.0


def _yellow(p):
    return (p[:, 0] > 220) & (p[:, 1] > 150) & (p[:, 1] < 215) & (p[:, 2] < 70)


def _blue(p):
    return (p[:, 2] > 200) & (p[:, 0] < 120) & (p[:, 1] > 120) & (p[:, 1] < 200)


def screen(img: np.ndarray) -> str:
    """'menu' | 'result' | 'other' for a 720x1280 RGB frame."""
    if img.shape[0] != 1280 or img.shape[1] != 720:
        return "other"
    if _frac(img, OK_BOX, _blue) >= MIN_FRAC:
        return "result"
    if _frac(img, BATTLE_BOX, _yellow) >= MIN_FRAC:
        return "menu"
    return "other"
