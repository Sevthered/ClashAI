"""Opponent plays from the screen, for the opponent-elixir counter.

``ScreenOppPlays.update(t_sec, detections)`` takes each read's ENEMY unit detections (``perception.Detection``)
and returns the opponent's new card plays; ``LiveOppElixir`` feeds them to ``opp_elixir_count.OppElixirCounter``
(the accounting layer the simulator path uses: start 6.0, the measured regen schedule, cap 10, a play the estimate
cannot afford re-bases it up) and answers the estimate at any time.

Screen detections have no ids and noisy names, so plays are found from TRACKS:
  * a detection continues the nearest open enemy track within ``MATCH_R`` tiles (any name: the detector's names
    flicker between similar units); a track unseen for ``COAST_S`` is closed;
  * a new track becomes a BODY once seen in ``CONFIRM_HITS`` reads; its unit = the most frequent name so far;
  * bodies of one unit born within ``GROUP_S`` seconds and ``GROUP_R`` tiles of each other are ONE play; the card
    is the direct-deploy card of that unit (BuildABot game_data ``summons``) whose body count is closest to the
    group's (skeleton: 3 -> Skeletons, many -> Skeleton Army), troop cards preferred when the group was born in
    the opponent's half and spell cards (Goblin Barrel, Barbarian Barrel) when born in mine;
  * a body is a SPAWN, never charged, when a unit that spawns it (``spawns`` / ``death_spawns`` / a card's extra
    ``units``: Witch -> skeleton, Goblin Hut -> spear goblin, Golem -> golemite) is or was on the enemy board in
    the last ``PARENT_S`` seconds; and bodies first seen deep in my half (y > ``DEEP_Y``) that no spell or
    tunnelling card makes are a track the tracker lost, not a play;
  * a card not re-charged within ``REPLAY_S`` seconds (the corpus never saw the same card twice within 111 ticks).
Known gap: spells without bodies (Fireball, Zap, Log, Arrows, Rocket, ...) are invisible to the unit detector, so
the estimate runs HIGH by their cost, as the simulator path's counter does for the same cards.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from pipeline.opp_elixir_count import OppElixirCounter

MATCH_R = 1.5          # tiles: a detection continues a track within MATCH_R + MATCH_V x (seconds since last seen)
MATCH_V = 1.5          # tiles per second (fast troops ~1.5-2 tiles / s)
MATCH_MAX = 3.0        # ... capped: a 4.9-tile jump over a 3 s gap merged a new Mega Knight into an old track
COAST_S = 3.0          # a track unseen this long is closed (detector drop-outs of 1-2 s are common)
CONFIRM_HITS = 2
GROUP_S, GROUP_R = 1.5, 4.0
PARENT_S = 4.0
REPLAY_S = 8.0         # the same card twice inside this = one play seen twice (a cycle is 4 other cards)
DEEP_Y = 0.56          # board frame (me at the bottom): past the river and the bridge ends
POCKET_Y = 0.78        # with my princess on a lane down, they may deploy in its pocket: deep up to here on that lane
DEEP_CARDS = frozenset({"miner", "goblin_drill", "goblin_barrel", "barbarian_barrel", "graveyard", "royal_delivery"})


@dataclass
class Track:
    x: float
    y: float
    first_t: float
    last_t: float
    names: Counter = field(default_factory=Counter)
    hits: int = 0
    first_xy: tuple = (0.0, 0.0)
    body: bool = False
    read: int = -1                       # the read that last updated it: one detection per track per read


@dataclass
class OppPlay:
    t_sec: float
    card: str
    cost: float
    n_bodies: int
    x: float
    y: float


class ScreenOppPlays:
    def __init__(self):
        from .perception import game_data
        gd = game_data()
        cards, units = gd["cards"], gd["units"]
        self.cost = {c: float(v["cost"]) for c, v in cards.items() if v.get("cost") is not None}
        self.ctype = {c: v.get("type") for c, v in cards.items()}
        self.direct: dict[str, list[tuple[str, int, str]]] = {}         # unit -> [(card, count, type)]
        for c, v in cards.items():
            for s in v.get("summons") or []:
                self.direct.setdefault(s["unit"], []).append((c, int(s["count"]), v["type"]))
        self.parents: dict[str, set] = {}                                 # unit -> units that spawn it
        for u, v in units.items():
            for k in ("spawns", "death_spawns"):
                s = v.get(k)
                if s and s.get("unit"):
                    self.parents.setdefault(s["unit"], set()).add(u)
        for c, v in cards.items():                                        # Witch: units [witch, skeleton]
            main = {s["unit"] for s in v.get("summons") or []}
            for extra in set(v.get("units") or []) - main:
                self.parents.setdefault(extra, set()).update(main)
        self.reset()

    def reset(self) -> None:
        self.tracks: list[Track] = []
        self.pending: list[tuple[str, float, float, float]] = []         # unconfirmed-into-play bodies (unit, t, x, y)
        self.seen_units: dict[str, float] = {}                            # unit -> last time on the enemy board
        self.last_charge: dict[str, float] = {}
        self.plays: list[OppPlay] = []
        self.open_lanes: set = set()
        self.n_read = 0

    def _card_for(self, unit: str, n: int, deep: bool) -> Optional[str]:
        cands = [c for c in self.direct.get(unit, []) if c[0] in self.cost]
        if not cands:
            return None
        if deep:
            pref = [c for c in cands if c[2] == "spell" or c[0] in DEEP_CARDS]
            cands = pref or cands
        else:
            pref = [c for c in cands if c[2] != "spell"]
            cands = pref or cands
        return min(cands, key=lambda c: (abs(c[1] - n), self.cost[c[0]]))[0]

    def update(self, t: float, detections: Sequence, open_lanes: Sequence[str] = ()) -> list[OppPlay]:
        """``open_lanes``: 'L' / 'R' for each of my princess towers that is down (its pocket is deployable)."""
        self.open_lanes = set(open_lanes)
        self.n_read += 1
        enemy = [d for d in detections if d.side == 1]
        open_ = [tr for tr in self.tracks if t - tr.last_t <= COAST_S]
        self.tracks = open_
        used = set()
        for d in sorted(enemy, key=lambda d: -d.score):
            best, bd = None, float("inf")
            for i, tr in enumerate(self.tracks):
                if i in used or tr.read == self.n_read:
                    continue
                dist = float(np.hypot((d.x - tr.x) * 18, (d.y - tr.y) * 32))
                if dist <= min(MATCH_R + MATCH_V * max(t - tr.last_t, 0.5), MATCH_MAX) and dist < bd:
                    best, bd = i, dist
            if best is None:
                self.tracks.append(Track(d.x, d.y, t, t, Counter({d.bab: 1}), 1, (d.x, d.y), read=self.n_read))
                used.add(len(self.tracks) - 1)
            else:
                tr = self.tracks[best]
                tr.x, tr.y, tr.last_t, tr.hits, tr.read = d.x, d.y, t, tr.hits + 1, self.n_read
                tr.names[d.bab] += 1
                used.add(best)
        for tr in self.tracks:
            if tr.read == self.n_read:
                self.seen_units[tr.names.most_common(1)[0][0]] = t
            if not tr.body and tr.hits >= CONFIRM_HITS:
                tr.body = True
                self.pending.append((tr, tr.first_t, *tr.first_xy))
        return self._resolve(t)

    def _resolve(self, t: float) -> list[OppPlay]:
        """Group the pending bodies whose group window has closed into plays."""
        out, keep = [], []
        name = (lambda tr: tr.names.most_common(1)[0][0])      # majority name over the track so far
        while self.pending:
            tr0, t0, x0, y0 = self.pending.pop(0)
            if t - t0 < GROUP_S:
                keep.append((tr0, t0, x0, y0))
                continue
            u = name(tr0)
            group = [(tr0, t0, x0, y0)] + [b for b in self.pending if name(b[0]) == u and abs(b[1] - t0) <= GROUP_S
                                           and np.hypot((b[2] - x0) * 18, (b[3] - y0) * 32) <= GROUP_R]
            self.pending = [b for b in self.pending if b not in group]
            parents = self.parents.get(u, set())
            if any(t0 - self.seen_units.get(p, -1e9) <= PARENT_S for p in parents):
                continue                                                  # a spawn of a unit on their board
            lane = "L" if x0 < 0.5 else "R"
            deep = y0 > (POCKET_Y if lane in self.open_lanes else DEEP_Y)
            card = self._card_for(u, len(group), deep)
            if card is None:
                continue
            if deep and card not in DEEP_CARDS and self.ctype.get(card) != "spell":
                continue                                                  # a lost track crossing into my half
            if t0 - self.last_charge.get(card, -1e9) <= REPLAY_S:
                continue
            self.last_charge[card] = t0
            p = OppPlay(t0, card, self.cost[card], len(group), float(np.mean([b[2] for b in group])),
                        float(np.mean([b[3] for b in group])))
            self.plays.append(p)
            out.append(p)
        self.pending = keep + self.pending
        return out


# A screen "play" the estimate cannot afford by more than this is dropped as a misdetection (a renamed or re-found
# unit) instead of re-basing the estimate up as the exact engine-side counter does: on the two live matches of
# 2026-12-21 the re-base path fired 4-6 times per match on bursts like 15 elixir "played" in 4 s.
UNAFFORDABLE_SLACK = 1.0


class LiveOppElixir:
    """``update(t_sec, detections)`` -> the opponent's estimated elixir now (ticks = 20 per second)."""

    def __init__(self):
        self.detector = ScreenOppPlays()
        self.reset()

    def reset(self) -> None:
        self.detector.reset()
        self.counter = OppElixirCounter()
        self.dropped: list[OppPlay] = []
        self.cycle = OppCycle()

    def update(self, t_sec: float, detections: Sequence, open_lanes: Sequence[str] = ()) -> float:
        for p in self.detector.update(float(t_sec), detections, open_lanes):
            tick = int(round(p.t_sec * 20))
            if self.counter.at(max(self.counter.tick, tick)) + UNAFFORDABLE_SLACK < p.cost:
                self.dropped.append(p)
                continue
            self.counter.play(max(self.counter.tick, tick), p.card, p.cost)
            self.cycle.play(p.t_sec, p.card)
        return self.counter.at(max(self.counter.tick, int(round(float(t_sec) * 20))))


class OppCycle:
    """The opponent's deck and card cycle from their charged plays (LOGGING ONLY: no model input reads this yet).

    Clash Royale deals 4 cards to the hand and queues the other 4; a played card goes to the back of the queue and
    the queue's front comes into the hand. So with the deck known, the 4 most recent plays are NOT in hand and the
    oldest of them is the next card back in. The deck is the 8 distinct cards seen; past 8 (misread names) it is the
    8 seen MOST often, ties to the earliest, and a play outside it is kept as unknown (None) in the cycle, which then
    widens ``in_hand`` instead of naming a wrong card. Spells without bodies are not seen at all (opp_plays docstring),
    so a missed spell shifts the cycle: ``complete`` says only that 8 cards were seen, not that the cycle is right.
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.seen: Counter = Counter()
        self.first: dict[str, float] = {}
        self.history: list[tuple[float, str]] = []

    def play(self, t: float, card: str) -> None:
        self.seen[card] += 1
        self.first.setdefault(card, t)
        self.history.append((t, card))

    @property
    def deck(self) -> list[str]:
        ranked = sorted(self.seen, key=lambda c: (-self.seen[c], self.first[c]))
        return ranked[:8]

    def state(self) -> dict:
        deck = self.deck
        last4 = [c if c in deck else None for _, c in self.history[-4:]]
        complete = len(deck) == 8
        known_out = {c for c in last4 if c is not None}
        in_hand = sorted(set(deck) - known_out) if complete else None
        return {"deck": deck, "complete": complete, "last4": last4, "in_hand": in_hand,
                "next_in": last4[0] if complete and len(last4) == 4 else None,
                "n_plays": len(self.history), "distinct_seen": len(self.seen)}
