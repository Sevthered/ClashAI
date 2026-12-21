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
