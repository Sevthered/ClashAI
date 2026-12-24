"""Rule layers on top of the live policy's decision (match 13, 2026-12-21: the bot spent to 2-3 elixir on cheap plays,
the opponent's X-Bow landed at the right bridge with only Knight affordable, the gate read 0.10 / 0.28 on it, and at 4
elixir with Fireball allowed it played Archers while the X-Bow locked the princess, 2534 -> 1709 HP).

``SiegeWatch``: an enemy siege building (X-Bow, Mortar) read on two reads running at or past ``SIEGE_MIN_Y`` tiles
from the top (near the river: an attack, not a back-line defence) is a THREAT; the live player then forces an answer
card through the gate (at most ``MAX_FORCED`` per threat, ``FORCE_GAP_S`` apart) and aims a Fireball at the building.
It also remembers that the opponent HAS siege, which switches the elixir reserve on.

``reserve_mask``: with the reserve on, a play that would leave less than ``reserve`` elixir is blocked unless it
defends (an enemy unit read in my half) or I am about to leak (``LEAK_AT``+ elixir).

Coordinates are tiles from the top-left of the board (x 0..18, y 0..32); my half is y >= ``MY_HALF_Y``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

SIEGE = frozenset({"x_bow", "mortar"})
ANSWER_CARDS = ("knight", "tesla", "fireball", "archers")   # my deck's cards that stop a siege building
SIEGE_MIN_Y = 10.0          # X-Bow / Mortar range 11.5 tiles: from here on they reach my princesses (y ~25.5)
MY_HALF_Y = 17.0            # river rows are 15-16 from the top
SIEGE_MATCH_R = 2.0         # same building on the next read: within this many tiles
SIEGE_GONE_S = 2.0          # no siege read for this long: the threat is over
MAX_FORCED, FORCE_GAP_S = 2, 4.0
ANSWER_R = 6.0              # a forced troop / Tesla goes within this many tiles of the siege lane's bridge, my side
SIEGE_RESERVE = 4.0         # Fireball / Tesla cost: what the answer needs
LEAK_AT = 9                 # at 9+ elixir a play is never blocked (elixir would be wasted)


def _tiles(d) -> tuple[float, float]:
    return d.x * 18, d.y * 32


@dataclass
class SiegeWatch:
    seen_siege: bool = False                         # the opponent has shown a siege card this match
    threat: Optional[tuple[float, float]] = None     # tiles of the active threat's building
    threat_since: Optional[float] = None
    last_seen: Optional[float] = None
    forced: list = field(default_factory=list)       # t of answers forced for the active threat
    _prev: list = field(default_factory=list)        # (x, y) of siege reads on the last read

    def reset(self) -> None:
        self.__init__()

    def update(self, t: float, units: Sequence) -> Optional[tuple[float, float]]:
        """Call once per read with the read's units (real reads, held ones skipped). -> the threat's tiles or None."""
        cur = [_tiles(d) for d in units if d.side == 1 and d.bab in SIEGE and not getattr(d, "held", False)]
        confirmed = [p for p in cur if any(np.hypot(p[0] - q[0], p[1] - q[1]) <= SIEGE_MATCH_R for q in self._prev)]
        self._prev = cur
        if confirmed:
            self.seen_siege = True
            attack = [p for p in confirmed if p[1] >= SIEGE_MIN_Y]
            if attack:
                p = max(attack, key=lambda p: p[1])          # the one deepest toward me
                if self.threat is None:
                    self.threat_since, self.forced = t, []
                self.threat, self.last_seen = p, t
        if self.threat is not None and (self.last_seen is None or t - self.last_seen > SIEGE_GONE_S):
            self.threat, self.threat_since, self.forced = None, None, []
        return self.threat

    def should_force(self, t: float) -> bool:
        return self.threat is not None and len(self.forced) < MAX_FORCED and \
            (not self.forced or t - self.forced[-1] >= FORCE_GAP_S)

    def answered(self, t: float) -> None:
        """An answer card was played (forced, or the model's own choice) against the active threat."""
        if self.threat is not None:
            self.forced.append(t)


def defending(units: Sequence) -> bool:
    """An enemy unit (real read) in my half."""
    return any(d.side == 1 and not getattr(d, "held", False) and d.y * 32 >= MY_HALF_Y for d in units)


def reserve_mask(allowed: np.ndarray, costs: Sequence[float], elixir: float, units: Sequence,
                 reserve: float) -> np.ndarray:
    """``allowed`` with every slot whose play would leave < ``reserve`` elixir cleared, unless ``defending(units)``
    or ``elixir >= LEAK_AT``. ``reserve`` <= 0: unchanged."""
    allowed = np.asarray(allowed, bool)
    if reserve <= 0 or elixir >= LEAK_AT or defending(units):
        return allowed
    keep = np.array([elixir - c >= reserve for c in costs], bool)
    return allowed & keep


# ---------------------------------------------------------------------------------------------------------------
# Win conditions (auto18, 74-77 s: a Balloon was read from y 11 with Tesla in hand at 4-5 elixir; the gate sat at
# 0.06-0.19 until 77 s, the Tesla went live ~1.5 s later and the Balloon reached my tower). A building-targeting win
# condition confirmed on two reads, heading my way between WIN_MIN_Y and WIN_MAX_Y, forces ONE answer early, before
# the 1.2-1.9 s deploy delay makes it late. Tesla goes to the pull spot (centre, toward the lane); a troop goes to the
# lane in front of my tower.
# ---------------------------------------------------------------------------------------------------------------
WINCON_AIR = frozenset({"balloon", "lava_hound", "skeleton_barrel"})
WINCON_GROUND = frozenset({"hog", "hog_rider", "royal_hog", "ram_rider", "battle_ram", "giant", "royal_giant", "golem",
                           "electro_giant", "goblin_giant"})
WINCON = WINCON_AIR | WINCON_GROUND
WIN_ANSWERS_AIR = ("tesla", "archers")
WIN_ANSWERS_GROUND = ("tesla", "knight", "skeletons")
WIN_MIN_Y, WIN_MAX_Y = 8.0, 19.0
WIN_MATCH_R, WIN_GAP_S = 3.0, 6.0
PULL_Y, PULL_DX, PULL_R = 21.0, 2.5, 3.0     # Tesla: tiles from the top / from the centre toward the lane / radius
# Tesla v Hog Rider goes on one exact corner (owner, 2026-12-24): simulated over the 39 lone Hogs of the live logs 154 mean tower damage, against 341 on
# the centre column the model takes inside PULL_R. Hog only: for Royal Hogs, Ram Rider and Battle Ram the centre column is the better one.
HOG_TESLA = {"hog_rider": (1.0, 21.0), "hog": (1.0, 21.0)}      # tiles from the centre toward the lane / from the top
# The reader often loses a unit for one read, which restarted the two-read confirmation: a Hog Rider sighting counts this long (owner, 2026-12-24)
WIN_MEMORY_S = 1.3
LANE_Y, LANE_R = 19.5, 3.0                   # troops: in front of my tower in the threat's lane


@dataclass
class WinconThreat:
    name: str
    x: float                                  # tiles
    y: float
    air: bool


@dataclass
class WinconWatch:
    last_forced: Optional[float] = None
    _prev: list = field(default_factory=list)   # (name, x, y, t) of the last WIN_MEMORY_S
    _last_read: Optional[float] = None
    _forced_tracks: list = field(default_factory=list)   # (name, x, y, t) answered

    def reset(self) -> None:
        self.__init__()

    def update(self, t: float, units: Sequence) -> Optional[WinconThreat]:
        """The deepest confirmed, approaching enemy win condition not yet answered, or None (real reads only)."""
        cur = [(d.bab, d.x * 18, d.y * 32) for d in units
               if d.side == 1 and d.bab in WINCON and not getattr(d, "held", False)]
        best = None
        old = [p for p in self._prev if p[3] == self._last_read or (p[0] in HOG_TESLA and 0 <= t - p[3] <= WIN_MEMORY_S)]     # the last read always counts
        for n, x, y in cur:
            prev = [p for p in old if p[0] == n and np.hypot(p[1] - x, p[2] - y) <= WIN_MATCH_R]
            prev = [p for p in prev if p[3] == max(q[3] for q in prev)]          # its newest sighting only
            if not prev or not WIN_MIN_Y <= y <= WIN_MAX_Y:
                continue
            if y < max(p[2] for p in prev) - 0.3:            # moving away from me
                continue
            if any(f[0] == n and abs(f[1] - x) <= WIN_MATCH_R and t - f[3] <= 12.0 and y >= f[2] - 1.0
                   for f in self._forced_tracks):            # this one was answered already
                continue
            if best is None or y > best.y:
                best = WinconThreat(n, x, y, n in WINCON_AIR)
        self._prev, self._last_read = [p for p in old if 0 <= t - p[3] <= WIN_MEMORY_S] + [(*c, t) for c in cur], t
        return best

    def should_force(self, t: float) -> bool:
        return self.last_forced is None or t - self.last_forced >= WIN_GAP_S

    def answered(self, t: float, th: WinconThreat) -> None:
        self.last_forced = t
        self._forced_tracks = [f for f in self._forced_tracks if t - f[3] <= 12.0] + [(th.name, th.x, th.y, t)]


def wincon_spot(card: str, th: WinconThreat) -> tuple[float, float, float]:
    """(x, y, radius) in tiles where the forced answer ``card`` should go against ``th``."""
    side = 1.0 if th.x >= 9.0 else -1.0
    if card == "tesla":
        return 9.0 + side * PULL_DX, PULL_Y, PULL_R
    return float(np.clip(th.x, 1.5, 16.5)), LANE_Y, LANE_R


def hog_tesla_spot(th: WinconThreat, units: Sequence) -> Optional[tuple[float, float]]:
    """The exact corner (tiles from the left / top) for a Tesla against a Hog Rider; None for other threats, or when a building of mine stands there."""
    if th.name not in HOG_TESLA:
        return None
    dx, y = HOG_TESLA[th.name]
    x = 9.0 + (dx if th.x >= 9.0 else -dx)
    taken = any(u.side == 0 and u.bab in ("x_bow", "tesla") and max(abs(u.x * 18 - x), abs(u.y * 32 - y)) < 2.5 for u in units)
    return None if taken else (x, y)
