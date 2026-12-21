"""Spell events from what the screen readers already see (no spell detector): research D8, approach 1.

``SpellInference.update(t, reads, my_casts)`` returns new ``SpellEvent`` s: a spell (candidates ranked), where, when,
which side, from which signal. Signals (D8 section 5):

  * TOWER  -- a step drop in one of MY towers' HP readings (summed over ``WAVE_S`` for Arrows' three waves) that
    equals a spell's crown-tower damage at some card level (``game_data.json``: level-1 damage x
    ``multipliers[L-1]`` / 100, rounded down, x ``crown_tower_damage_percent`` / 100, also rounded down) within
    ``DMG_TOL``. Units hit towers too: confidence drops when an enemy unit stands within ``TOWER_CLEAR`` tiles.
  * GROUP  -- two or more of MY confirmed unit tracks vanishing in the same read and staying gone ``GONE_S``,
    inside a circle a spell covers: the spell is at their centroid; candidates are the spells whose radius covers
    the spread. Splash troops kill groups too: confidence drops with an enemy unit within ``SPLASH_NEAR`` tiles.
  * BODY   -- the unit detector's own ``giant_snowball`` class, enemy side.
Spells hitting the OPPONENT's towers or units are taken to be mine when I cast a spell in the last ``OWN_S`` within
``OWN_R`` tiles (own-action subtraction); otherwise they are left unattributed (side -1). Effects on MY towers and
units are the opponent's (my spells do not hurt my own side).

Spawn spells (Goblin / Barbarian Barrel, Graveyard, Royal Delivery) already come out of ``opp_plays`` as plays from
their bodies. Not seen at all: spells that hit nothing visible (a Log on an empty lane, Rage, Clone, Mirror), damage
that does not kill (the detector has no HP bars), and spells shorter than a read interval when nothing dies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .perception import game_data

LEVELS = range(9, 16)            # opponent card levels considered (displayed levels)
DMG_TOL = 0.03                   # relative tolerance on a tower drop
DMG_ABS = 4.0                    # and an absolute floor (digit-read and rounding noise)
WAVE_S = 1.3                     # Arrows' waves land within this; drops on one tower inside it are summed
ISOLATE_S = 2.5                  # a spell drop has no other drop on that tower this close before or after it: a unit
                                 # hitting a tower repeats the same drop every hit (match 1: 295 every 2 s, a Mega Knight)
TOWER_CLEAR = 5.0                # tiles from the tower footprint: an enemy unit this close in the last NEAR_S may be it
NEAR_S = 2.0
GONE_S = 1.5                     # a vanished track must stay gone this long to count as a death
SAME_READ_S = 0.6                # deaths this close in time are one group
# Match 8 of 2026-12-21, checked frame by frame: the 3 group events it logged with MIN_GROUP 2 / SPLASH_NEAR 5 were all
# false (a skirmish, troops fighting at a tower, my own Electro Spirit chain; no opponent spell in sight). Raised to a
# swarm wiped at once with no enemy unit within 7 tiles; still logging only.
MIN_GROUP = 4
MAX_SPREAD = 3.0                 # tiles: the largest damaging spell radius (3.5) less detector jitter
SPLASH_NEAR = 7.0                # tiles: an enemy unit this close (last NEAR_S) can be the killer: no event
# spells that KILL (a group-death cause); Tornado, Freeze, Rage, Clone, Mirror, Vines, Heal do not
KILLING = frozenset({"zap", "arrows", "the_log", "fireball", "rocket", "lightning", "poison", "earthquake",
                     "giant_snowball", "barbarian_barrel", "void", "goblin_curse"})
OWN_S, OWN_R = 3.0, 3.0
TRACK_R = 1.5                    # tiles: my-unit track continuation per read (my units are slower than the read)
CONFIRM = 3
# units that leave the screen without dying: Tesla hides underground with no target (match 2: a "tesla + skeleton"
# group death); never death evidence
HIDES = frozenset({"tesla"})
# MY towers in TOWER order 0..2 (K, L, R): footprint centres in tiles from the top-left (devices/mi9se_720x1280)
MY_TOWERS = [(9.0, 29.0), (3.5, 25.5), (14.5, 25.5)]
TOWER_HALF = [2.0, 1.5, 1.5]


@dataclass
class SpellEvent:
    t: float
    x: float                     # board frame [0, 1]
    y: float
    side: int                    # 1 = opponent, 0 = mine, -1 = unknown
    signal: str                  # 'tower' | 'group' | 'body'
    candidates: list             # [(spell, score)], best first
    conf: float
    detail: dict = field(default_factory=dict)

    @property
    def spell(self) -> Optional[str]:
        return self.candidates[0][0] if self.candidates else None


@dataclass
class _Track:
    x: float
    y: float
    unit: str
    last_t: float
    hits: int = 1
    gone_t: Optional[float] = None


class SpellInference:
    def __init__(self, deck_spells: Optional[Sequence[str]] = None):
        gd = game_data()
        mult = gd["multipliers"]
        self.cards = gd["cards"]
        self.spells = {c: v["spell"] for c, v in self.cards.items() if v.get("type") == "spell" and v.get("spell")}
        self.tower_dmg: dict[str, list[tuple[int, float]]] = {}       # spell -> [(level, crown-tower damage)]
        for s, v in self.spells.items():
            if v.get("damage") and v.get("crown_tower_damage_percent"):
                waves = int(v.get("waves") or 1)
                self.tower_dmg[s] = [(L, waves * float(int(int(v["damage"] * mult[L - 1] / 100)
                                                        * v["crown_tower_damage_percent"] / 100)))
                                     for L in LEVELS]
        self.radius = {s: float(v["radius"]) for s, v in self.spells.items() if v.get("radius")}
        self.restrict: Optional[set] = set(deck_spells) if deck_spells else None
        self.reset()

    def reset(self) -> None:
        self.prev_hp: list[Optional[tuple[float, int]]] = [None] * 3   # my towers: (t, hp) of the last read
        self.drops: list[list[tuple[float, float]]] = [[], [], []]     # (t, drop) not yet resolved
        self.tracks: list[_Track] = []
        self.deaths: list[tuple[float, float, float, str]] = []        # (t, x, y, unit) tiles, pending grouping
        self.events: list[SpellEvent] = []
        self.snow_seen: list[tuple[float, float, float]] = []
        self.enemy_hist: list[tuple[float, list]] = []                  # (t, [(x, y) tiles]) of the last NEAR_S
        self.done_drops: list[list[tuple[float, float]]] = [[], [], []]  # resolved drops (isolation check)

    def known_deck(self, deck: Sequence[str]) -> None:
        """Restrict candidates to the spells in the opponent's deck once ``opp_plays.OppCycle`` has 8 cards."""
        sp = {c for c in deck if c in self.spells}
        self.restrict = sp or self.restrict

    def _allowed(self, s: str) -> bool:
        return self.restrict is None or s in self.restrict

    # ------------------------------------------------------------------ signals
    def _enemy_near(self, x: float, y: float, r: float, t0: float) -> float:
        """Closest enemy unit to tile (x, y) over the reads in [t0 - NEAR_S, now] (99 = none)."""
        d = [float(np.hypot(ex - x, ey - y)) for tt, pts in self.enemy_hist if tt >= t0 - NEAR_S for ex, ey in pts]
        return min(d, default=99.0)

    def _tower(self, t: float, hp: Sequence[Optional[int]], enemy: list) -> list[SpellEvent]:
        out = []
        for i in range(3):
            v = hp[i]
            if v is None:
                continue
            p = self.prev_hp[i]
            self.prev_hp[i] = (t, v)
            if p is not None and 0 < p[1] - v < 2000 and t - p[0] <= 1.1:
                self.drops[i].append((t, float(p[1] - v)))
        for i in range(3):
            if not self.drops[i] or t - self.drops[i][0][0] < WAVE_S + ISOLATE_S:
                continue
            t0 = self.drops[i][0][0]
            win = [d for d in self.drops[i] if d[0] - t0 <= WAVE_S]
            self.drops[i] = [d for d in self.drops[i] if d[0] - t0 > WAVE_S]
            prior = [d for d in self.done_drops[i] if t0 - d[0] <= ISOLATE_S]
            after = [d for d in self.drops[i] if d[0] - (win[-1][0]) <= ISOLATE_S]
            self.done_drops[i] = [d for d in self.done_drops[i] if t - d[0] <= 10.0] + win
            if prior or after:
                continue                                              # a run of hits: a unit, not a spell
            total, first = sum(d[1] for d in win), win[0][1]
            cands = []
            for s, table in self.tower_dmg.items():
                if not self._allowed(s):
                    continue
                multi = self.spells[s].get("waves", 1) > 1
                if not multi and len(win) > 1:
                    continue                                          # a one-hit spell does not land twice
                target = total if multi else first
                best = min(table, key=lambda ld: abs(ld[1] - target))
                err = abs(best[1] - target)
                if err <= max(DMG_ABS, DMG_TOL * best[1]):
                    cands.append((s, round(1.0 - err / max(1.0, best[1]), 3), best[0]))
            if not cands:
                continue
            cx, cy = MY_TOWERS[i]
            near = max(0.0, self._enemy_near(cx, cy, 0.0, t0) - TOWER_HALF[i])
            if near <= TOWER_CLEAR:
                continue                                              # an enemy unit at the tower may be the damage
            conf = 0.8
            cands.sort(key=lambda c: -c[1])
            out.append(SpellEvent(t0, cx / 18, cy / 32, 1, "tower", [(c[0], c[1]) for c in cands], conf,
                                  {"tower": i, "drop": first, "total": total, "levels": {c[0]: c[2] for c in cands},
                                   "enemy_near_tiles": round(near, 2)}))
        return out

    def _group(self, t: float, mine: list, enemy: list) -> list[SpellEvent]:
        used = set()
        for d in sorted(mine, key=lambda d: -d.score):
            dx, dy = d.x * 18, d.y * 32
            best, bd = None, TRACK_R
            for k, tr in enumerate(self.tracks):
                if k in used or tr.gone_t is not None and t - tr.gone_t > GONE_S:
                    continue
                dist = float(np.hypot(dx - tr.x, dy - tr.y))
                if dist <= bd:
                    best, bd = k, dist
            if best is None:
                self.tracks.append(_Track(dx, dy, d.bab, t))
                used.add(len(self.tracks) - 1)
            else:
                tr = self.tracks[best]
                tr.x, tr.y, tr.last_t, tr.hits, tr.gone_t = dx, dy, t, tr.hits + 1, None
                used.add(best)
        keep = []
        for k, tr in enumerate(self.tracks):
            if k not in used and tr.gone_t is None:
                tr.gone_t = t
            if tr.gone_t is not None and t - tr.gone_t >= GONE_S:
                if tr.hits >= CONFIRM:
                    self.deaths.append((tr.gone_t, tr.x, tr.y, tr.unit))
                continue
            keep.append(tr)
        self.tracks = keep
        out = []
        self.deaths.sort()
        while self.deaths:
            t0 = self.deaths[0][0]
            grp = [d for d in self.deaths if d[0] - t0 <= SAME_READ_S]
            self.deaths = [d for d in self.deaths if d[0] - t0 > SAME_READ_S]
            if len(grp) < MIN_GROUP:
                continue
            pts = np.array([[d[1], d[2]] for d in grp])
            c = pts.mean(0)
            spread = float(np.max(np.hypot(*(pts - c).T)))
            if spread > MAX_SPREAD:
                continue
            near = self._enemy_near(float(c[0]), float(c[1]), 0.0, t0)
            if near < SPLASH_NEAR:
                continue                                              # an enemy unit there may have killed them
            cands = [(s, round(1.0 - spread / (r + 0.5), 3)) for s, r in self.radius.items()
                     if r + 0.5 >= spread and s in KILLING and self._allowed(s)]
            if not cands:
                continue
            cands.sort(key=lambda c: (-c[1], self.radius[c[0]]))
            conf = min(0.8, 0.3 + 0.15 * len(grp))
            out.append(SpellEvent(t0, c[0] / 18, c[1] / 32, 1, "group", cands, round(conf, 3),
                                  {"n": len(grp), "units": [d[3] for d in grp], "spread": round(spread, 2),
                                   "enemy_near_tiles": round(float(near), 2)}))
        return out

    def _body(self, t: float, enemy: list) -> list[SpellEvent]:
        out = []
        for e in enemy:
            if e.bab != "giant_snowball":
                continue
            if any(t - ts <= 2.0 and np.hypot((e.x - xs) * 18, (e.y - ys) * 32) <= 4.0 for ts, xs, ys in self.snow_seen):
                continue
            self.snow_seen.append((t, e.x, e.y))
            out.append(SpellEvent(t, e.x, e.y, 1, "body", [("giant_snowball", 1.0)], 0.9, {}))
        return out

    # ------------------------------------------------------------------ all
    def update(self, t: float, units: Sequence, my_tower_hp: Sequence[Optional[int]],
               my_casts: Sequence[tuple[float, str, float, float]] = ()) -> list[SpellEvent]:
        """``units``: the read's detections (after ``LivePolicy.own_fix``); ``my_tower_hp``: raw HP reads of MY king,
        left and right princess (TOWER order 0..2); ``my_casts``: my plays as (t_sec, card, x, y) board frame."""
        mine = [u for u in units if u.side == 0 and u.bab not in HIDES]
        enemy = [u for u in units if u.side == 1]
        self.enemy_hist = [h for h in self.enemy_hist if t - h[0] <= NEAR_S + WAVE_S + ISOLATE_S + GONE_S + 1.0]
        self.enemy_hist.append((t, [(e.x * 18, e.y * 32) for e in enemy]))
        ev = self._tower(t, my_tower_hp, enemy) + self._group(t, mine, enemy) + self._body(t, enemy)
        for e in ev:                                   # MY spell on their stuff never shows here (signals read my
            for tc, card, x, y in my_casts:            # side), but keep the subtraction for spawned/body signals
                if (card in self.spells and abs(e.t - tc) <= OWN_S
                        and np.hypot((e.x - x) * 18, (e.y - y) * 32) <= OWN_R and e.signal == "body"):
                    e.side = 0
        self.events += ev
        return ev
