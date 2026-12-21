"""Live-reader noise for the sim panel: a BoardState as the LIVE agent would see it (research/2026-12-21-reader-noise).

``e1_view.live_view`` (the panel's existing hook) degrades at fixed rates from an older detector and changes things
the live agent (``pipeline/live/agent.py``) never does (redrawn conf, side unknown, floored elixir, no opp elixir).
This layer only does what the live reader measurably does, each at a given rate, so one error can be costed at a
time:

``recall=R``  each unit (both sides) is kept with probability R (live dropout 23-27% per read; enemy units per read
              1.4-1.6 against 2.4 in the training rows).
``junk=J``    Poisson(J x real enemy units) spurious ENEMY troops of a random detector troop class, within ~1 tile
              of a random real unit, or anywhere on the board when there is none (live: 31-41% of enemy detections
              are seen on one read only; 39-46 distinct enemy names in a match).
``pos=S``     gaussian position noise, S tiles per axis.
``team=W``    each unit's side flipped with probability W (my Archers read as enemy, match 14).
``hp``        every unit's hp_frac 1.0 (the live detector has no HP; the agent feeds 1.0, flagged known).

Spec: comma list, e.g. ``recall=0.6,junk=0.35,pos=0.45,team=0.15,hp``; ``none`` or empty = no noise (identity).
Towers, spells, elixir, hand and time are untouched. Deterministic under the rng.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from pipeline import vocab
from pipeline.obs_contract import BoardState, Unit

TILES_X, TILES_Y = 18.0, 32.0
JUNK_NEAR_TILES = 1.0


@dataclass(frozen=True)
class LiveNoise:
    recall: float = 1.0
    junk: float = 0.0
    pos: float = 0.0
    team: float = 0.0
    hp: bool = False

    @property
    def active(self) -> bool:
        return self.recall < 1.0 or self.junk > 0 or self.pos > 0 or self.team > 0 or self.hp


def parse_live_noise(spec: Optional[str]) -> LiveNoise:
    """``--obs-noise`` spec -> LiveNoise (module docstring). Raises ValueError on a bad name or value."""
    if spec is None or str(spec).strip().lower() in ("", "none"):
        return LiveNoise()
    kw: dict = {}
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        name, _, val = part.partition("=")
        if name == "hp":
            if val:
                raise ValueError("obs-noise 'hp' takes no value")
            kw["hp"] = True
        elif name in ("recall", "junk", "pos", "team"):
            v = float(val)
            if name in ("recall", "team") and not 0.0 <= v <= 1.0 or v < 0:
                raise ValueError(f"obs-noise {name}={val} out of range")
            kw[name] = v
        else:
            raise ValueError(f"bad obs-noise component {name!r} (recall, junk, pos, team, hp)")
    return LiveNoise(**kw)


_TROOPS: Optional[np.ndarray] = None


def _troop_classes() -> np.ndarray:
    global _TROOPS
    if _TROOPS is None:
        _TROOPS = np.array([i for i in range(vocab.N_DETECTOR) if vocab.kind_of(i) == "troop"], np.int64)
    return _TROOPS


def apply_live_noise(bs: BoardState, rng: np.random.Generator, n: LiveNoise) -> BoardState:
    """``bs`` (the learner's view, MY frame: side 0 = mine, 1 = enemy) with ``n``'s noise. No-op when inactive."""
    if not n.active:
        return bs
    out: list[Unit] = []
    for u in bs.units:
        if n.recall < 1.0 and rng.random() >= n.recall:
            continue
        x, y, side = u.x, u.y, u.side
        if n.pos > 0:
            x = float(np.clip(x + rng.normal(0.0, n.pos) / TILES_X, 0.0, 1.0))
            y = float(np.clip(y + rng.normal(0.0, n.pos) / TILES_Y, 0.0, 1.0))
        if n.team > 0 and side in (0, 1) and rng.random() < n.team:
            side = 1 - side
        out.append(replace(u, x=x, y=y, side=side, hp_frac=1.0 if n.hp else u.hp_frac))
    if n.junk > 0:
        enemies = [u for u in bs.units if u.side == 1]
        k = int(rng.poisson(n.junk * len(enemies))) if enemies else int(rng.poisson(n.junk))
        troops = _troop_classes()
        for _ in range(k):
            cls = int(troops[rng.integers(len(troops))])
            if bs.units:
                src = bs.units[int(rng.integers(len(bs.units)))]
                x = float(np.clip(src.x + rng.normal(0.0, JUNK_NEAR_TILES) / TILES_X, 0.0, 1.0))
                y = float(np.clip(src.y + rng.normal(0.0, JUNK_NEAR_TILES) / TILES_Y, 0.0, 1.0))
            else:
                x, y = float(rng.random()), float(rng.random())
            out.append(Unit(cls, 1, x, y, 1.0, None, None, 1.0, 0))
    return replace(bs, units=tuple(out))
