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

Opt-in keys that make it closer to the live reader (2026-12-21 review: the A9 arm was harsher than live); their
defaults are the behaviour above, so a spec without them reproduces older runs bit for bit:

``side=enemy|both``   which units recall / pos / team act on (default both). The dropout rates were measured on
                      enemy detections only; ``hp`` stays on every unit (the agent feeds 1.0 for mine too). With
                      ``enemy`` a team flip is enemy -> mine only, so the one live sighting (my Archers read as enemy,
                      m14) is not modelled.
``coast=K``           the live agent's hold (``pipeline/live/agent.py`` ``LiveAgent.coast``, COAST_S / COAST_R /
                      COAST_HITS): an enemy detection seen on COAST_HITS (2) reads running and missing from this read
                      (a same-class enemy detection within COAST_R tiles is the same unit) is added back at its last
                      read position, for up to K reads in a row. Live holds for COAST_S 0.75 s at the 0.5 s
                      decision cadence = one missed read; the sim learner decides every 10 ticks (0.5 s) too, so
                      K=1 mirrors live (a decision after a landed play can come later; K counts reads, not seconds).
                      As live, a held track never counts as a hit (a re-read after a hold starts again at one hit),
                      junk and dead units are held like any other detection, and only enemy detections (after the
                      team flip) are held. Default 0 = no memory.
``junk_mode=near_enemy|anywhere``   ``near_enemy``: every junk detection sits within ~1 tile of a REAL enemy unit
                      (a wrong extra detection on a real body) and an enemy-free board gets none; default ``anywhere``
                      (near any unit, uniform on an empty board).

Spec: comma list, e.g. ``recall=0.6,junk=0.35,pos=0.45,team=0.15,hp``; ``none`` or empty = no noise (identity).
Towers, spells, elixir, hand and time are untouched. Deterministic under the rng.

State (``coast`` only): the hold memory rides on the LiveNoise object (``_mem``, not compared). ``parse_live_noise``
returns a fresh one each call and ``e1_eval.Match._setup`` parses one per side per match, so memory is per match;
search_s0's ``fork_into`` deep-copies the side, so a fork's reads never advance the real match. Safety nets: a read
whose ``t_sec`` is below the last one clears the memory (a new match), and a second read at the same ``t_sec``
(``prepare`` re-run on a tick) is answered from the memory before the first, not counted as another read.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from pipeline import vocab
from pipeline.obs_contract import BoardState, Unit

TILES_X, TILES_Y = 18.0, 32.0
JUNK_NEAR_TILES = 1.0
# pipeline/live/agent.py: a same-name detection within COAST_R tiles is the same unit; held after COAST_HITS reads running
COAST_R, COAST_HITS = 3.0, 2
SIDES, JUNK_MODES = ("both", "enemy"), ("anywhere", "near_enemy")


@dataclass(frozen=True)
class LiveNoise:
    recall: float = 1.0
    junk: float = 0.0
    pos: float = 0.0
    team: float = 0.0
    hp: bool = False
    side: str = "both"
    coast: int = 0
    junk_mode: str = "anywhere"
    _mem: dict = field(default_factory=dict, init=False, compare=False, repr=False)   # coast memory (docstring)

    @property
    def active(self) -> bool:
        return self.recall < 1.0 or self.junk > 0 or self.pos > 0 or self.team > 0 or self.hp or self.coast > 0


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
        elif name == "side":
            if val not in SIDES:
                raise ValueError(f"obs-noise side={val!r} not in {SIDES}")
            kw["side"] = val
        elif name == "junk_mode":
            if val not in JUNK_MODES:
                raise ValueError(f"obs-noise junk_mode={val!r} not in {JUNK_MODES}")
            kw["junk_mode"] = val
        elif name == "coast":
            if not val.isdigit():
                raise ValueError(f"obs-noise coast={val!r}: a whole number of reads >= 0")
            kw["coast"] = int(val)
        else:
            raise ValueError(f"bad obs-noise component {name!r} (recall, junk, pos, team, hp, side, coast, junk_mode)")
    return LiveNoise(**kw)


_TROOPS: Optional[np.ndarray] = None


def _troop_classes() -> np.ndarray:
    global _TROOPS
    if _TROOPS is None:
        _TROOPS = np.array([i for i in range(vocab.N_DETECTOR) if vocab.kind_of(i) == "troop"], np.int64)
    return _TROOPS


def apply_live_noise(bs: BoardState, rng: np.random.Generator, n: LiveNoise) -> BoardState:
    """``bs`` (the learner's view, MY frame: side 0 = mine, 1 = enemy) with ``n``'s noise. No-op when inactive.
    With ``coast`` > 0 it reads and updates ``n``'s per-match memory (module docstring)."""
    if not n.active:
        return bs
    out: list[Unit] = []
    for u in bs.units:
        if n.side == "enemy" and u.side != 1:                # side=enemy: my units only get the hp flag
            out.append(replace(u, hp_frac=1.0) if n.hp else u)
            continue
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
        if n.junk_mode == "near_enemy":                      # beside a real enemy body; none on an enemy-free board
            k, srcs = (int(rng.poisson(n.junk * len(enemies))) if enemies else 0), enemies
        else:
            k, srcs = (int(rng.poisson(n.junk * len(enemies))) if enemies else int(rng.poisson(n.junk))), bs.units
        troops = _troop_classes()
        for _ in range(k):
            cls = int(troops[rng.integers(len(troops))])
            if srcs:
                src = srcs[int(rng.integers(len(srcs)))]
                x = float(np.clip(src.x + rng.normal(0.0, JUNK_NEAR_TILES) / TILES_X, 0.0, 1.0))
                y = float(np.clip(src.y + rng.normal(0.0, JUNK_NEAR_TILES) / TILES_Y, 0.0, 1.0))
            else:
                x, y = float(rng.random()), float(rng.random())
            out.append(Unit(cls, 1, x, y, 1.0, None, None, 1.0, 0))
    if n.coast > 0:
        out.extend(_coast(n, float(bs.t_sec), [u for u in out if u.side == 1]))
    return replace(bs, units=tuple(out))


def _same(a: Unit, b: Unit) -> bool:
    return a.cls == b.cls and float(np.hypot((a.x - b.x) * TILES_X, (a.y - b.y) * TILES_Y)) <= COAST_R


def _coast(n: LiveNoise, t: float, cur: list[Unit]) -> list[Unit]:
    """agent.LiveAgent.coast on this read's enemy detections ``cur``, counted in reads: -> the held units to add.
    Tracks are (unit, hits, misses); a real detection has misses 0, a held one the reads it has been missing."""
    mem = n._mem
    if not mem or t < mem["t"]:                              # first read, or time went back (a new match)
        mem.clear()
        mem.update(t=t, before=[], after=[])
    elif t > mem["t"]:                                       # a new read; == : the same frame again, re-answered
        mem.update(t=t, before=mem["after"])
    prev = mem["before"]
    tracks = []
    for d in cur:
        hits = 1 + max((h for p, h, miss in prev if miss == 0 and _same(d, p)), default=0)
        tracks.append((d, hits, 0))
    held = [(p, h, miss + 1) for p, h, miss in prev
            if h >= COAST_HITS and miss < n.coast and not any(_same(d, p) for d in cur)]
    mem["after"] = tracks + held
    return [p for p, _, _ in held]
