"""The live player: phone frames -> screen reads -> the generalist policy -> taps.

    python -m pipeline.live.agent --dry-run        # decide, never tap (default --ckpt / --tau: the live policy)
    python -m pipeline.live.agent                  # play
    python -m pipeline.live.agent --ckpt ... --frames DIR                               # offline, on record.py frames

The operator starts each match; this never navigates menus. While the timer reads (``Perception``: a battle),
every ``--decide-every`` seconds it builds the obs contract's ``BoardState`` from the reads (units at their feet,
hand / next, elixir pips, tower HP fractions, the clock from the on-screen timer), turns it into the GenModel row
exactly as the simulator path does (``to_tokens`` -> ``GenPolicy.row``; my last 3 accepted plays as ``past``),
and decides with ``live_decide`` (gate vs ``--tau``, card argmax over AFFORDABLE + READY hand cards, then the
card's cell argmax). A play taps the hand position holding that card, then the cell centre. It counts as accepted
when the hand position empties within ``--confirm-s``; otherwise it is logged as unconfirmed and not put in
``past``. Phone at ``wm size 720x1280`` + ``wm density 240`` (devices/mi9se_720x1280.yaml).

Every decision is one JSON line in ``--log`` (reads, p_gate, decision, taps), so a match can be audited after.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Optional

import numpy as np

# my account's forms (battle log 2026-12-22: evolved Tesla and Archers, a plain Knight)
XBOW30_ENGINE = ["Xbow", "Tesla@evolution", "Knight", "Archer@evolution", "Fireball", "Skeletons",
                 "ElectroSpirit", "Log"]
XBOW30_BAB = ["x_bow", "tesla", "knight", "archers", "fireball", "skeletons", "electro_spirit", "the_log"]
COSTS = {"x_bow": 6, "tesla": 4, "knight": 3, "archers": 3, "fireball": 4, "skeletons": 1, "electro_spirit": 1,
         "the_log": 2}
# What the training rows always carried (measured on data/gen/xbow30_ft_ws80.npz, 2026-12-21): unit hp known (flag 1),
# deploying / age unknown, conf exactly 1.0, opponent elixir known (mean 5.8), my elixir flagged exact, every tower's hp
# known. The first live match fed the detector score as conf, hp / opp elixir / tower hp as unknown, elixir as inexact;
# the gate sat at 0.14-0.28 with 4-8 elixir while towers fell (8% of decisions above tau 0.35). Matching the training
# rows on that match's logged reads: 25%.
OPP_ELIXIR_PRIOR = 5.8
CORNER_CARDS = frozenset({"tesla"})          # placed on tile corners in the replays (see LivePolicy.decide)
# Lead: the simulator path shows the policy the board extrapolated 26 ticks (1.3 s) ahead to cover its action delay
# (e1_eval cfg extrapolate_ticks); live, a tap lands ~0.5-1 s after the frame it was decided on (0.5 s loop, ~0.1 s
# reads, the two-read hand check, ~0.2 s tap-to-game). Without it Tesla went down after Hogs / Rams had crossed
# (matches 2-6). Enemy units are moved along their own measured velocity by LEAD_S; MAX_SPEED (tiles/s, BuildABot
# unit_tracker) caps a velocity from a mismatched pair; a unit seen once has no velocity and stays put.
# 1.3 s from 2026-12-21 (owner): the sim's live config, where the policy was scored, decides on the board advanced 26
# ticks (search_s0 live_cfg extrapolate_ticks 26 = action_delay_ticks 26); sim arm A7 (delay 1.5 s, lead 0.5 s) cost
# 14.5 points vs A8 (lead matched) +0.5; a Log goes solid +1.2-1.8 s after its decision frame (match 14). Offline on
# auto23 m11: 92% of play/wait calls unchanged vs 0.5, same card in 60/68 plays. Was 0.5 (frame-to-tap only).
LEAD_S, MAX_SPEED, VEL_MATCH_R = 1.3, 3.0, 2.0
# My own building can fire the detector's ENEMY channel (match 1: my X-Bow at tile (2.6, 20) read as theirs): an enemy
# detection of a unit my cards make, within OWN_PLAY_R tiles of where I played that card in the last OWN_PLAY_S, is mine.
OWN_PLAY_R, OWN_PLAY_S = 2.0, 40.0
# ... but only my BUILDINGS stay put that long; a troop walks off its spot, and an enemy Knight / Archers / Skeletons
# reaching where I played mine within 40 s was flipped to mine (review 2026-12-21): troops get OWN_TROOP_S.
OWN_TROOP_S, OWN_BUILDINGS = 4.0, frozenset({"x_bow", "tesla"})
# Detector dropouts (match 11, 2:15: Sparky + Hunter at the left bridge missed for the one read the model chose on, so
# it Logged a Skeleton instead): an enemy detection not re-read is held at its last (led) position for COAST_S, i.e.
# through ONE missed read at the 0.5 s cadence (BuildABot unit_tracker coasts 0.6 s); a re-read is a same-name
# detection within COAST_R tiles. Longer holds would feed dead units to the policy (training boards drop them at once).
# Match 13 held up to 7 one-read junk detections (elixir golems, phoenix egg, Goblinstein): only a detection read on
# COAST_HITS reads running is held (BuildABot CONFIRM_HITS 2).
COAST_S, COAST_R, COAST_HITS = 0.75, 3.0, 2
# A hold is ONE missed read, not a time: after a play the confirm wait leaves 0.85-2 s between reads (review
# 2026-12-21), which wiped every track and every lead velocity. GAP_S bounds how old that previous read may be.
GAP_S = 2.5
PRINCESS_FULL_FALLBACK, KING_PER_PRINCESS = 3052.0, 4824.0 / 3052.0   # level 11 HP; king / princess ratio
MY_KING_FULL = 4824.0      # this account's King (battle log 2026-12-21); its princesses are 2534, another level


# The game puts a corner card on the corner LEFT of the tap (floor), and our board x is ~1.5 px short at the centre: 234
# Teslas tapped on the corner itself (auto23-27) landed one tile left from x = 7 on (y was right in all). So the tap goes
# half a tile right of the corner it is meant for.
CORNER_TAP_DX = 0.5
# My own just-played card, until the reader sees it: a card lands ~1.6 s after its decision frame and then deploys in
# gold, unread (auto23-27: Knight read in 1-10% of reads up to 2.5 s after the play, Tesla 2-4% at 1.5-2.5 s, both 60-80%
# after). Training boards show it from the next tick; without it the model spent again (142 of 617 plays of auto26/27
# would not have fired). (detector name, vocab key, x and y offset in tiles)
OWN_SHOW_S, OWN_SHOW_BUILDING_S, OWN_SHOW_R = 2.6, 3.0, 3.0
OWN_BODIES = {"knight": [("knight", "knight", 0.0, 0.0)], "tesla": [("tesla", "tesla", 0.0, 0.0)],
              "x_bow": [("x_bow", "x_bow", 0.0, 0.0)], "electro_spirit": [("electro_spirit", "electro_spirit", 0.0, 0.0)],
              "archers": [("archer", "archers", -0.5, 0.0), ("archer", "archers", 0.5, 0.0)],
              "skeletons": [("skeleton", "skeletons", -0.5, 0.3), ("skeleton", "skeletons", 0.5, 0.3),
                            ("skeleton", "skeletons", 0.0, -0.6)]}     # the formations of the training rows
# A frame this old in a battle is a frozen stream (the timer alone changes the screen every second): no decision on it;
# after STALE_REOPEN_S the video link is opened again.
STALE_S, STALE_REOPEN_S = 2.0, 8.0
# A clock this far back from the last one read (three reads running) is a new match; a match first read later than
# LATE_START_S was joined midway. (An overtime "+1:40" misread as "1:40" gives 60 s or more, never a new match.)
NEW_MATCH_BACK_S, NEW_MATCH_MAX_S, LATE_START_S = 30.0, 60.0, 20.0
LEAVE_S = 30.0              # after the last match: this long to clear the result screens


def tap_point(card: str, x: float, y: float) -> tuple[float, float]:
    """Where to tap so that ``card`` lands on the board point ``snap_tap`` chose."""
    return (min(x + CORNER_TAP_DX / 18, 1.0), y) if card in CORNER_CARDS else (x, y)


def snap_tap(card: str, x: float, y: float) -> tuple[float, float]:
    """Board point (x, y) -> where the card should land. The game places on whole tiles, and a half-tile cell centre sits 0.25 tile
    (~6 px) from a tile edge (match 5's X-Bow landed on the 12/11 boundary; 11.5 tiles from my back wall is out of
    the enemy princess's reach, 12.5 is the pros' lock spot): tap the centre of the tile the point lies in, except
    for ``CORNER_CARDS``, which the game centres on tile corners (R1 review: every Tesla in the replays has
    x, y % 1000 == 0; X-Bow, Cannon, troops and spells sit at 500): the nearest corner (tapped at ``tap_point``)."""
    if card in CORNER_CARDS:
        return float(np.round(x * 18) / 18), float(np.round(y * 32) / 32)
    return float((np.floor(x * 18) + 0.5) / 18), float((np.floor(y * 32) + 0.5) / 32)


class MatchClock:
    """Seconds since the match start, continuous: the on-screen timer only shows whole seconds (R1 review: 65 of 137
    decisions of match 1 shared a ``t_sec`` with the one before, so ``lead`` had no time step and the opponent tracker
    opened duplicate tracks). The timer's value ``s`` covers (s - 1, s]; from the host time its value was first seen,
    the clock advances with the host clock, capped at ``s``."""

    def __init__(self):
        self.reset()

    # A timer read far from where the clock should be (review 2026-12-21: "+1:40" in overtime read as "1:40" moves t
    # from 200 to 80; every consumer then loses its history) is taken only once JUMP_CONFIRM reads running agree on it.
    JUMP_S, JUMP_CONFIRM = 3.0, 3

    def reset(self) -> None:
        self.shown: Optional[float] = None
        self.since: float = 0.0
        self.cand: Optional[tuple[float, float]] = None     # (t_sec, host) of an unconfirmed jump
        self.cand_n = 0

    def __call__(self, t_sec: float, host: float) -> float:
        if self.shown is not None and t_sec != self.shown:
            if abs(float(t_sec) - (self.shown + float(host) - self.since)) > self.JUMP_S:
                c = self.cand
                if c is not None and abs(float(t_sec) - (c[0] + float(host) - c[1])) <= 1.5:
                    self.cand_n += 1
                else:
                    self.cand, self.cand_n = (float(t_sec), float(host)), 1
                if self.cand_n < self.JUMP_CONFIRM:
                    t_sec = self.shown                          # hold the clock: one misread is not a jump
            else:
                self.cand, self.cand_n = None, 0
        if self.shown is None or t_sec != self.shown:
            self.cand, self.cand_n = None, 0
            self.shown, self.since = float(t_sec), float(host)
        return min(self.shown, self.shown - 1.0 + (float(host) - self.since)) if self.shown > 0 else self.shown


class TowerTracker:
    """Tower HP fractions from noisy digit reads. Max HP: both princesses of a side are the same level, so each
    takes the larger of the two sides' first readings (review 2026-12-21: a first misread, 352 for 3052, or a first
    read after damage, froze a tower at 100% all match); a reading above the max that holds for ``recover_s`` raises
    it. A king shows no number until hit: until it reads, its max is re-derived from its side's princess max x
    4824/3052 (same level). A lower reading is taken at once; a HIGHER one only once readings above the current value
    have held for ``recover_s`` (BuildABot HPFilter's RECOVER_SECONDS: a misread low value, or a wrong rubble call, is
    undone; match 3 of 2026-12-21 kept a princess at 0 while it read 2572); a missing read keeps the last value; a
    princess unread for ``rubble_s`` after being damaged below ``rubble_frac`` counts as destroyed (0)."""

    # A drop bigger than this needs the NEXT reading to agree (within BIG_DROP_AGREE) before it is taken (BuildABot
    # HPFilter BIG_DROP): match 6 of 2026-12-21 read one tower as 2726 and 276 alternately (a dropped digit) and held
    # it at 9% for a minute, which the policy took as a tower to finish.
    BIG_DROP, BIG_DROP_AGREE = 1000.0, 0.03
    MAX_HP = 7500.0                       # a read above this is a misread (match 6 read 23534); king ~7032 at level 15

    # A damaged princess (below RUBBLE_LONG_FRAC) unread for RUBBLE_LONG_S is rubble (auto23 matches 3 and 7: my
    # princess fell from 1775 / 1456 in one burst and was fed as alive at ~70% for two minutes). Standing princesses
    # do go unread for a while (auto23/24 logs, old reader: full ones up to 12.4 s, one at 70% for 11 s, one at 55%
    # for 5.5 s) and the true falls stayed unread for 120 s, hence 15 s. A later reading still undoes the call.
    RUBBLE_LONG_S, RUBBLE_LONG_FRAC = 15.0, 0.75
    # A max is trusted once two reads running agree on it (CONFIRM_TOL): one misread (5052 for 3052) must not become
    # the side's max for the rest of the match; a held higher read raises the max only by more than RAISE_MIN
    # (auto24: a 3092 misread for 3052 held a second and became both princesses' max).
    CONFIRM_TOL, RAISE_MIN = 0.01, 0.05
    GAP_S = 5.0

    def __init__(self, rubble_s: float = 2.0, rubble_frac: float = 0.35, recover_s: float = 1.0,
                 my_king_max: Optional[float] = None, late_start: bool = False):
        self.late_start = late_start            # first seen mid-match: a princess never read may be down already
        self.pending_low: list[Optional[float]] = [None] * 6
        self.max = [None] * 6
        self.cur: list[Optional[float]] = [None] * 6
        self.unread_since: list[Optional[float]] = [None] * 6
        self.gap = [False] * 6                  # read again after GAP_S unread, nothing taken yet: a king may have fallen far meanwhile
        self.cand: list[Optional[tuple[float, int]]] = [None] * 6   # (value, reads running agreeing on it)
        self.conf_max: list[Optional[float]] = [None] * 6           # largest value two reads running agreed on
        self.higher_since: list[Optional[float]] = [None] * 6
        self.rubble_s, self.rubble_frac, self.recover_s = rubble_s, rubble_frac, recover_s
        self.my_king_max = my_king_max          # my own King's full HP when known (my princesses are another level)

    @staticmethod
    def dropped_digit(v: float, ref: Optional[float]) -> bool:
        """``v`` reads as ``ref`` with one digit missing (4824 -> 484, 2726 -> 276): the digit model's typical misread
        (auto23, 2026-12-21: the enemy king read 484 for whole matches)."""
        if ref is None:
            return False
        s, r = str(int(v)), str(int(round(ref)))
        # a dropped leading digit can leave a leading zero: 1052 -> "052" reads 52 (auto23 match 16)
        return any((r[:k] + r[k + 1:]).lstrip("0") == s for k in range(len(r))) and len(r) > len(s)

    @staticmethod
    def lost_digit(v: float, ref: Optional[float], king: bool) -> bool:
        """``v`` reads as a value at or a little below ``ref`` with one digit missing: damage and a dropped digit on
        the same read (1511 read 151, 1110 read 110: neighbouring 1s merge; auto24 match 9 held 110 for 60 s). A
        princess can really fall a whole digit place in one burst (2286 -> 882), so for her the leading digit must
        stay; a King's fall is never that fast. auto23-27: refused 11 times, every time a misread."""
        if ref is None or ref < 1000:
            return False
        s, r = str(int(v)), str(int(round(ref)))
        if len(s) != len(r) - 1 or not (king or s[0] == r[0]):
            return False
        return any(int(s[:k] + d + s[k:]) <= ref for k in range(len(s) + 1) for d in "0123456789" if k or d != "0")

    def update(self, hp: list[Optional[int]], now: float) -> tuple[list[Optional[float]], list[bool]]:
        for i, v in enumerate(hp):
            raw = v                                          # digits were read: the tower stands, even if v is refused
            if v is not None and self.unread_since[i] is not None and now - self.unread_since[i] >= self.GAP_S:
                self.gap[i] = True
            if v is not None and v > self.MAX_HP:
                v = None
            ref_max = self.max[i]
            if ref_max is None and i not in (0, 3):          # a princess's first read: its sibling's trusted max
                ref_max = self.conf_max[i - 1 if i in (2, 5) else i + 1]
            if v is not None and ref_max is not None and self.cur[i] is None and self.dropped_digit(v, ref_max):
                v = None                                     # a first read 484 against 4824, 352 against 3052
            if v is not None and any(self.dropped_digit(v, ref) or (not self.gap[i] and self.lost_digit(v, ref, i in (0, 3)))
                                     for ref in (self.cur[i], self.pending_low[i])):
                v = None                                     # 2726 -> 276; a real fall never drops a whole digit place
            if v is not None:
                if self.max[i] is None or (self.cur[i] is None and v > self.max[i]):
                    self.max[i] = float(v)
                big = self.cur[i] is not None and self.cur[i] - v > self.BIG_DROP
                if big:
                    pl = self.pending_low[i]
                    # confirmed by the next reading: the same value, or lower still (R1 review: a tower falling
                    # 2028 -> 647 -> rubble never confirmed 647 and stayed "alive at 80%" to the end of match 1)
                    if pl is not None and v <= pl * (1.0 + self.BIG_DROP_AGREE):
                        self.cur[i], self.pending_low[i], self.higher_since[i] = float(v), None, None
                    else:
                        self.pending_low[i] = float(v)       # wait for the next reading to agree
                elif self.cur[i] is None or v <= self.cur[i]:
                    self.cur[i] = float(v)
                    self.higher_since[i] = None
                    self.pending_low[i] = None
                elif self.higher_since[i] is None:
                    self.pending_low[i] = None
                    self.higher_since[i] = now
                elif now - self.higher_since[i] >= self.recover_s:
                    if v > self.max[i] * (1.0 + self.RAISE_MIN):   # a first read below the real max (damage, misread)
                        self.max[i] = float(v)
                    self.cur[i] = min(float(v), self.max[i])
                    self.higher_since[i] = None
                self.unread_since[i] = None
                if self.cur[i] is not None and abs(self.cur[i] - v) <= self.CONFIRM_TOL * v:   # a value TAKEN
                    self.gap[i] = False
                    c = self.cand[i]
                    self.cand[i] = ((c[0], c[1] + 1) if c and abs(v - c[0]) <= self.CONFIRM_TOL * c[0]
                                    else (float(v), 1))
                    if self.cand[i][1] >= 2:
                        self.conf_max[i] = max(self.conf_max[i] or 0.0, self.cand[i][0])
            elif raw is not None:                            # a refused misread (2184 read as 284) is not rubble
                self.unread_since[i] = None
            elif self.unread_since[i] is None:
                self.unread_since[i] = now
        for side in (0, 3):
            # princesses of a side are one level: each takes the side's largest TRUSTED max (else its own first read)
            conf = [self.conf_max[j] for j in (side + 1, side + 2) if self.conf_max[j] is not None]
            for j in (side + 1, side + 2):
                if self.max[j] is not None and conf:
                    self.max[j] = max(conf)
            pm = [self.max[j] for j in (side + 1, side + 2) if self.max[j] is not None]
            if self.cur[side] is None:                        # a king not read yet: max from its princesses
                self.max[side] = ((self.my_king_max if side == 0 and self.my_king_max else None)
                                  or (max(pm) if pm else PRINCESS_FULL_FALLBACK) * KING_PER_PRINCESS)
        frac, alive = [], []
        for i in range(6):
            m, c = self.max[i], self.cur[i]
            f = None if c is None else max(0.0, min(1.0, c / m))
            low = f if self.pending_low[i] is None else min(f if f is not None else 1.0, self.pending_low[i] / m)
            unread = None if self.unread_since[i] is None else now - self.unread_since[i]
            gone = (i not in (0, 3) and unread is not None and low is not None
                    and ((low < self.rubble_frac and unread >= self.rubble_s)
                         or (low < self.RUBBLE_LONG_FRAC and unread >= self.RUBBLE_LONG_S)))
            # standing princesses read within 2 s of a match start (244 of 244, auto23-27)
            gone = gone or (self.late_start and i not in (0, 3) and self.max[i] is None and unread is not None
                            and unread >= self.RUBBLE_LONG_S)
            if gone:
                f, self.cur[i] = 0.0, (None if self.max[i] is None else 0.0)
            frac.append(1.0 if (f is None and i in (0, 3)) else f)
            alive.append(not (f is not None and f <= 0.0))
        return frac, alive


class LivePolicy:
    def __init__(self, ckpt: Path, *, tau: float, device: str = "cpu"):
        from pipeline import e1_eval as E
        from pipeline import vocab
        self.E = E
        self.policy, self.info = E.load_policy(ckpt, device)
        if not self.info.get("gen"):
            raise SystemExit(f"{ckpt} is not a generalist (GenModel) checkpoint")
        self.grid = self.info["grid"]
        self.tau, self.device = tau, device
        self.deck = E.selfplay_deck(XBOW30_ENGINE)
        self.slot_of_bab = {k: self.deck.slot_of(k) for k in XBOW30_BAB}
        if sorted(self.slot_of_bab.values()) != list(range(8)):
            raise RuntimeError(f"deck slots do not cover the hand names: {self.slot_of_bab}")
        ix = {self.deck.slot_of(vocab.engine_key(n)): i for i, n in enumerate(XBOW30_ENGINE)}
        self.slot_card, self.slot_form = self.policy.slot_ident(XBOW30_ENGINE, ix)
        self.costs = [float(COSTS[next(k for k, s in self.slot_of_bab.items() if s == slot)]) for slot in range(8)]
        self.done: list[tuple[int, int, float, float]] = []    # my accepted plays (tick, slot, x, y)
        self.prev_hand: Optional[list] = None                   # the previous read's hand (stability check)
        self.lead_s = LEAD_S
        self.last_elixir: Optional[int] = None                  # the last elixir that read (an unread one holds it)
        self.prev_enemy: list = []                               # (t, bab, x_tiles, y_tiles) of the last read
        self.tracks: list = []                                   # (t_last_read, Detection) of enemies, for coast()
        from .guards import SiegeWatch, WinconWatch
        self.siege = SiegeWatch()
        self.wincon = WinconWatch()
        self.threat_guard = True
        self.wincon_guard = True
        self.reserve = 0.0                                       # elixir kept back always (0 = only after siege)
        self.siege_reserve = True                                # keep guards.SIEGE_RESERVE once siege was seen
        from .perception import game_data
        cards = game_data()["cards"]
        self.units_of = {c: set(cards[c].get("units") or []) for c in XBOW30_BAB}
        self.flying = {u: bool(v.get("flying")) for u, v in game_data()["units"].items()}
        self.speed = {u: v.get("speed") for u, v in game_data()["units"].items()}
        self.log_guard = True

    def new_match(self) -> None:
        """Forget everything one match taught (live and offline loops call this at a match start)."""
        self.done, self.prev_hand, self.prev_enemy, self.last_elixir = [], None, [], None
        self.tracks, self.hand_mem, self.next_mem, self._pending, self.played = [], None, None, [], []
        self.siege.reset()
        self.wincon.reset()

    def _slot_played(self, pos: int, card: str) -> None:
        """A play of ``card`` from hand position ``pos`` took: the slot gets the next card (blank for ~1.3 s; it was fed
        as an empty card, which training never has), and the card of my third play before this one becomes the next
        (auto24-27: 1135 of 1141 arriving cards and 946 of 949 new next cards follow the cycle)."""
        self.played = getattr(self, "played", []) + [card]
        if getattr(self, "hand_mem", None):
            self.hand_mem[pos] = getattr(self, "next_mem", None)
        self.next_mem = self.played[-4] if len(self.played) >= 4 else None

    def confirm(self) -> None:
        """The last decision's tap was confirmed (or a dry / offline run): only now does a guard count it as answered
        (review 2026-12-21: an unconfirmed or blocked tap used up a forced siege answer and muted the wincon guard)."""
        for f in getattr(self, "_pending", []):
            f()
        self._pending = []

    def own_fix(self, reads) -> None:
        """In place: an ENEMY detection of a unit my cards make, within OWN_PLAY_R tiles of where I played that
        card in the last OWN_PLAY_S seconds, is mine (call once per read, before the board and the counter)."""
        t_now = float(reads.t_sec)
        card_of_slot = {sl: k for k, sl in self.slot_of_bab.items()}
        recent = [(card_of_slot[sl], x, y) for tk, sl, x, y in self.done
                  if 0.0 <= t_now - tk / 20.0 <= (OWN_PLAY_S if card_of_slot[sl] in OWN_BUILDINGS else OWN_TROOP_S)]
        for d in reads.units:
            if d.side == 1 and any(d.bab in self.units_of[c] and np.hypot((d.x - x) * 18, (d.y - y) * 32) <= OWN_PLAY_R
                                   for c, x, y in recent):
                d.side = 0

    def lead(self, reads) -> dict:
        """In place: each ENEMY detection moved by its velocity (from the nearest same-name detection of the last read)
        x ``lead_s``; returns {"moved": n, "max_tiles": largest shift}. Call once per read, after ``own_fix``."""
        t = float(reads.t_sec)
        cur = [(d, d.x * 18, d.y * 32) for d in reads.units if d.side == 1]
        moved, big = 0, 0.0
        prev = [p for p in self.prev_enemy if 0 < t - p[0] <= GAP_S]
        for d, x, y in cur:
            d.y0 = y
            cands = [p for p in prev if p[1] == d.bab and np.hypot(x - p[2], y - p[3]) <= VEL_MATCH_R]
            if not cands or self.lead_s <= 0:
                continue
            p = min(cands, key=lambda p: np.hypot(x - p[2], y - p[3]))
            dt = t - p[0]
            vx, vy = (x - p[2]) / dt, (y - p[3]) / dt
            sp = float(np.hypot(vx, vy))
            if sp > MAX_SPEED:
                vx, vy = vx * MAX_SPEED / sp, vy * MAX_SPEED / sp
            d.vx, d.vy = float(vx), float(vy)
            nx, ny = x + vx * self.lead_s, y + vy * self.lead_s
            d.x, d.y = float(np.clip(nx / 18, 0, 1)), float(np.clip(ny / 32, 0, 1))
            moved += 1
            big = max(big, float(np.hypot(nx - x, ny - y)))
        # the MEASURED positions, not the led ones; an enemy missed on this read keeps its last one for 1.5 s (match 14,
        # 9.5 s: Wall Breakers missed for one read -> no velocity, no lead, and the Log landed behind them)
        kept = [p for p in prev if not any(p[1] == d.bab and np.hypot(x - p[2], y - p[3]) <= VEL_MATCH_R + 1.5
                                           for d, x, y in cur)]
        self.prev_enemy = [(t, d.bab, x, y) for d, x, y in cur] + kept
        return {"moved": moved, "max_tiles": round(big, 2)}

    def coast(self, reads, hold: bool = True) -> int:
        """In place: set each enemy detection's ``hits`` (reads running it was seen on: a same-name enemy within
        COAST_R tiles on the last read) and, with ``hold``, add to ``reads.units`` each enemy of the previous read (at
        most GAP_S old, never itself held) seen on COAST_HITS+ reads running that this read lacks, flagged ``held``;
        returns how many were held. Call
        after ``lead`` (positions held are the led ones) and after the opponent counter and the spell layer, which
        must see only real reads."""
        from dataclasses import replace
        t = float(reads.t_sec)
        cur = [d for d in reads.units if d.side == 1]
        recent = [(t0, p) for t0, p in self.tracks if 0 < t - t0 <= GAP_S]
        near = lambda d, p: d.bab == p.bab and np.hypot((d.x - p.x) * 18, (d.y - p.y) * 32) <= COAST_R
        for d in cur:
            prev = [p for t0, p in recent if t0 < t and not p.held and near(d, p)]
            d.hits = 1 + max((p.hits for p in prev), default=0)
        held = [(t0, p) for t0, p in recent                 # never held twice: one missed read only
                if hold and not p.held and p.hits >= COAST_HITS and not any(near(d, p) for d in cur)]
        self.tracks = [(t, replace(d, held=False)) for d in cur] + [(t0, replace(p, held=True)) for t0, p in held]

        def moved(t0, p):                                # a held unit walks on along its measured velocity
            if p.vx is None or p.vy is None:              # (review 2026-12-21: after a 2 s gap it sat ~4 tiles back)
                return replace(p, held=True)
            dt = t - t0
            return replace(p, held=True, x=float(np.clip(p.x + p.vx * dt / 18, 0, 1)),
                           y=float(np.clip(p.y + p.vy * dt / 32, 0, 1)))
        reads.units.extend(moved(t0, p) for t0, p in held)
        return len(held)

    def show_own(self, reads) -> int:
        """In place: add my cards accepted in the last OWN_SHOW_S that this read lacks, where they were played, flagged
        ``held`` (see OWN_BODIES). Returns the bodies added. Call after ``coast``."""
        from .perception import Detection
        t, n = float(reads.t_sec), 0
        card_of_slot = {sl: k for k, sl in self.slot_of_bab.items()}
        for tk, sl, x, y in self.done:
            card = card_of_slot[sl]
            show_s = OWN_SHOW_BUILDING_S if card in OWN_BUILDINGS else OWN_SHOW_S
            if card not in OWN_BODIES or not 0.0 <= t - tk / 20.0 <= show_s:
                continue
            if any(d.side == 0 and d.bab == OWN_BODIES[card][0][0]
                   and np.hypot((d.x - x) * 18, (d.y - y) * 32) <= OWN_SHOW_R for d in reads.units):
                continue
            for bab, key, dx, dy in OWN_BODIES[card]:
                reads.units.append(Detection(key, 0, float(np.clip(x + dx / 18, 0, 1)), float(np.clip(y + dy / 32, 0, 1)),
                                             0.9, bab, held=True))
                n += 1
        return n

    def board(self, reads, frac, alive, opp_elixir: float = OPP_ELIXIR_PRIOR):
        from pipeline import obs_contract as OC
        units = []
        for d in reads.units:
            if d.key is None:
                continue
            cls = OC._fold_evo(d.key)
            units.append(OC.Unit(cls, d.side, d.x, d.y, 1.0, None, None, 1.0))
        # training boards carry no spell tokens (compact frames hold no effects; review 2026-12-21): a spell-class
        # detection (giant_snowball, ...) is dropped, not fed as an input the model never saw
        spells = ()
        units = tuple(u for u in units if not OC.vocab.is_spell(u.cls))
        towers = []
        for i, (side, (kind, lane)) in enumerate([(s, kl) for s in (0, 1) for kl in OC.TOWER_ORDER]):
            f = 1.0 if frac[i] is None else frac[i]          # never read yet: full (training never had unknown hp)
            towers.append(OC.Tower(side, kind, lane, f if alive[i] else 0.0, alive[i]))
        t = float(reads.t_sec)
        dbl, ot = OC._phase(t)
        if reads.elixir is not None:
            self.last_elixir = int(reads.elixir)
        el = self.last_elixir if self.last_elixir is not None else 0   # R2: an unread elixir was fed as 0.5
        # an unread hand slot (22% of live decisions, review 2026-12-21) was fed as the pad card, which training
        # almost never has: the model sees the slot's last read card instead. Playability still needs a fresh read.
        mem = getattr(self, "hand_mem", None) or [None] * len(reads.hand)
        names = [c or mem[i] for i, c in enumerate(reads.hand)]
        self.hand_mem = [c or mem[i] for i, c in enumerate(reads.hand)]
        # while a slot is blank the next box still shows the card on its way into it
        nxt_name = reads.next_card if reads.next_card and reads.next_card not in names else getattr(self, "next_mem", None)
        self.next_mem = nxt_name
        hand = tuple(self.deck.card_ids[self.slot_of_bab[c]] if c else -1 for c in names)
        nxt = self.deck.card_ids[self.slot_of_bab[nxt_name]] if nxt_name else -1
        return OC.BoardState(source="live", t_sec=t, t_source="timer", double_elixir=dbl, overtime=ot,
                             my_elixir=min(10.0, float(el) + (0.5 if el < 10 else 0.0)),
                             my_elixir_exact=True, opp_elixir=float(opp_elixir),
                             my_hand=hand, my_next=nxt, towers=tuple(towers), units=units, spells=spells,
                             deck=self.deck.card_ids)

    def _cell_near(self, enc, slot: int, tx: float, ty: float, r: float) -> int:
        """The model's best cell for ``slot`` among cells in my half (y >= guards.MY_HALF_Y tiles) within ``r`` tiles
        of tile (tx, ty) (the forced answer's spot: match 13 offline, a forced Archers went behind my king)."""
        import torch
        from pipeline.model_v3 import cell_xy
        from . import guards as G
        with torch.no_grad():
            lg = self.policy.cell_logits(enc, torch.tensor([slot], device=self.device))[0].float().cpu().numpy()
        xy = np.array([cell_xy(c, self.grid) for c in range(lg.shape[0])]) * [18, 32]
        ok = (xy[:, 1] >= G.MY_HALF_Y) & (np.hypot(xy[:, 0] - tx, xy[:, 1] - ty) <= r)
        return int(np.argmax(np.where(ok, lg, -np.inf))) if ok.any() else int(np.argmax(lg))

    def decide(self, reads, frac, alive, opp_elixir: float = OPP_ELIXIR_PRIOR, barrel=None) -> dict:
        """``reads`` after ``own_fix``; ``opp_elixir`` from ``opp_plays.LiveOppElixir`` (or the prior)."""
        from pipeline import obs_contract as OC
        from pipeline.dataset import _past
        from pipeline.model_v3 import cell_xy
        bs = self.board(reads, frac, alive, opp_elixir)
        tick = int(round(bs.t_sec * 20))
        self._pending = []                       # guard bookkeeping, run by confirm() once the tap is confirmed
        tok, mask, sc = OC.to_tokens(bs, self.E.MAX_U)
        past = _past(self.done, tick)
        row = self.policy.row(tok, mask, sc, past, self.slot_card, self.slot_form)
        enc, heads, pp, hand = self.policy.forward_batch([row], self.device)
        p = float(pp[0])
        ready_slots = np.zeros(8, bool)
        # a card is playable only if the LAST read showed it at the same position too: the reader misnames cards
        # mid-animation (the opening deal; a card sliding in after a play), and one bad read must not become a tap
        stable = self.prev_hand
        self.prev_hand = list(reads.hand)
        for pos, c in enumerate(reads.hand):
            if c and reads.ready[pos] and stable is not None and stable[pos] == c:
                ready_slots[self.slot_of_bab[c]] = True
        elixir = float(reads.elixir if reads.elixir is not None else (self.last_elixir or 0))
        allowed = self.E.allowed_slots(hand[0] & ready_slots, self.costs, elixir)
        if reads.elixir is None:                 # a match that ended with its clock still lit: hand slot 1 is "Play Again"
            allowed[:] = False                   # (186 of 21,316 reads of auto23-27, all but 12 in a match's last seconds)
        from . import guards as G
        t_now = float(reads.t_sec)
        threat = self.siege.update(t_now, reads.units)
        answer = np.zeros(8, bool)
        for c in G.ANSWER_CARDS:
            answer[self.slot_of_bab[c]] = True
        rule = None
        wth = self.wincon.update(t_now, reads.units)
        wans = np.zeros(8, bool)
        if wth is not None:
            for c in (G.WIN_ANSWERS_AIR if wth.air else G.WIN_ANSWERS_GROUND):
                wans[self.slot_of_bab[c]] = True
        my_tesla = any(u.side == 0 and u.bab == "tesla" and u.y * 32 >= G.MY_HALF_Y for u in reads.units)
        barrel_slot, log_held = None, False
        if barrel is not None:                           # the Log waits for its cast time (barrel.LOG_AFTER_LAUNCH_S)
            log_s, es_s = self.slot_of_bab["the_log"], self.slot_of_bab["electro_spirit"]
            if allowed[log_s]:
                barrel_slot = log_s if t_now >= getattr(barrel, "cast_at", 0.0) else None
                if barrel_slot is None:                  # kept for the barrel, not the model's to spend (owner 2026-12-23)
                    allowed = allowed.copy()
                    allowed[log_s], log_held = False, True
            elif allowed[es_s]:
                barrel_slot = es_s
        if self.threat_guard and threat is not None and self.siege.should_force(t_now) and (allowed & answer).any():
            d = self.E.live_decide(self.policy, enc, heads, p, allowed & answer, tau=self.tau, stalled=True,
                                   device=self.device)
            rule = "threat"
        elif barrel_slot is not None:                       # a Goblin Barrel in flight (pipeline.live.barrel)
            from pipeline.model_v3 import GRID_X, GRID_Y
            from .barrel import answer_spot
            card_b = next(k for k, sl in self.slot_of_bab.items() if sl == barrel_slot)
            bx, by = answer_spot(card_b, barrel)
            d = {"play": True, "slot": barrel_slot, "why": "barrel",
                 "cell": int(min(GRID_Y - 1, by / 32 * GRID_Y)) * GRID_X + int(min(GRID_X - 1, bx / 18 * GRID_X))}
            rule = "barrel"
        elif (self.wincon_guard and wth is not None and not my_tesla and self.wincon.should_force(t_now)
              and (allowed & wans).any()):
            d = self.E.live_decide(self.policy, enc, heads, p, allowed & wans, tau=self.tau, stalled=True,
                                   device=self.device)
            rule = "wincon"
            card_w = next(k for k, sl in self.slot_of_bab.items() if sl == d["slot"])
            wx, wy, wr = G.wincon_spot(card_w, wth)
            d = dict(d, cell=self._cell_near(enc, d["slot"], wx, wy, wr))
            def wincon_answered(w=self.wincon, t=t_now, th=wth): w.answered(t, th)
            wincon_answered.still = lambda c, x, y, air=wth.air: c in (("tesla", "archers") if air else ("tesla", "knight", "skeletons", "archers", "x_bow"))
            self._pending.append(wincon_answered)
        else:
            reserve = max(self.reserve, G.SIEGE_RESERVE if (self.siege_reserve and self.siege.seen_siege) else 0.0)
            if threat is None and reserve > 0:
                kept = G.reserve_mask(allowed, self.costs, elixir, reads.units, reserve)
                if (kept != allowed).any():
                    rule = "reserve"
                allowed = kept
            d = self.E.live_decide(self.policy, enc, heads, p, allowed, tau=self.tau, stalled=False,
                                   device=self.device)
            if rule == "reserve" and not d["play"] and d["why"] == "no_affordable":
                d = dict(d, why="reserve")
        if rule == "threat" and d["play"] and d["slot"] != self.slot_of_bab["fireball"]:
            d = dict(d, cell=self._cell_near(enc, d["slot"], threat[0], G.MY_HALF_Y + 0.5, G.ANSWER_R))
        guarded = None
        if self.log_guard and rule != "barrel" and d["play"] and d["slot"] == self.slot_of_bab["the_log"]:
            x0, y0 = cell_xy(d["cell"], self.grid)
            if not log_has_target(reads.units, x0 * 18, y0 * 32, self.flying):
                guarded = d["cell"]
                allowed = allowed.copy()
                allowed[d["slot"]] = False                      # the model picks again without the Log, or waits
                d = self.E.live_decide(self.policy, enc, heads, p, allowed, tau=self.tau, stalled=False,
                                       device=self.device)
        self._fwd = (enc, heads, allowed)                              # what options() ranks: this read's forward pass and playable cards
        if reads.elixir is None:
            d = dict(d, why="elixir_unread")
        d = dict(d, p_gate=round(p, 4), tick=tick, allowed=allowed.astype(int).tolist(), opp_elixir=round(float(opp_elixir), 2),
                 **({"log_guard_blocked_cell": guarded} if guarded is not None else {}),
                 **({"rule": rule} if rule else {}), **({"log_held": True} if log_held else {}),
                 **({"threat": [round(v, 2) for v in threat]} if threat is not None else {}),
                 **({"wincon": [wth.name, round(wth.x, 2), round(wth.y, 2)]} if wth is not None else {}))
        if d["play"]:
            x, y = cell_xy(d["cell"], self.grid)
            card0 = next(k for k, sl in self.slot_of_bab.items() if sl == d["slot"])
            if rule == "threat" and card0 == "fireball":
                x, y = threat[0] / 18, threat[1] / 32            # the building itself, not the model's cell
            if rule == "barrel":
                from .barrel import answer_spot
                bx, by = answer_spot(card0, barrel)
                x, y = bx / 18, by / 32
                d["barrel"] = barrel.tower
            elif rule == "wincon" and card0 == "tesla" and (spot := G.hog_tesla_spot(wth, reads.units)) is not None:
                x, y = spot[0] / 18, spot[1] / 32
                d["hog_tesla"] = True
            elif card0 == "the_log" and self.log_guard:
                y2 = log_aim_y(reads.units, x * 18, y * 32, self.flying, self.speed) / 32
                if y2 > y:
                    d["log_aim_from"] = round(y * 32, 2)
                    y = y2
            x, y = snap_tap(card0, x, y)
            if threat is not None and answer[d["slot"]] and (      # + 1 tile: snap_tap moves a tap up to ~0.7 tile
                    card0 == "fireball" or np.hypot(x * 18 - threat[0], y * 32 - (G.MY_HALF_Y + 0.5)) <= G.ANSWER_R + 1):
                # an answer card in the siege lane (review 2026-12-21: a Knight played anywhere used up a forced answer)
                def siege_answered(sg=self.siege, t=t_now): sg.answered(t)
                siege_answered.still = lambda c, x, y, th=threat: c in G.ANSWER_CARDS and (c == "fireball" or np.hypot(x - th[0], y - (G.MY_HALF_Y + 0.5)) <= G.ANSWER_R + 1)
                self._pending.append(siege_answered)
            card = next(k for k, s in self.slot_of_bab.items() if s == d["slot"])
            tx, ty = tap_point(card, x, y)
            d.update(x=round(x, 4), y=round(y, 4), tap=[round(tx, 4), round(ty, 4)], card=card, hand_pos=reads.hand.index(card))
            self._pending.append(lambda pos=d["hand_pos"], c=card: self._slot_played(pos, c))
        return d


    def options(self, reads, top_cards: int = 4, top_cells: int = 4, apart: float = 1.5) -> list[dict]:
        """The model's own best alternatives at the read ``decide`` was just called on: its ``top_cards`` best playable cards, each on its ``top_cells`` best places at
        least ``apart`` tiles from one another. In its order: [{card, slot, cell, x, y (tiles, from the left / OUR back line), cost}]."""
        import torch
        from pipeline.model_v3 import cell_xy
        enc, heads, allowed = self._fwd
        card_of = {s: k for k, s in self.slot_of_bab.items()}
        lg = np.where(allowed, heads["card"][0].float().cpu().numpy(), -np.inf)
        out = []
        for slot in [int(s) for s in np.argsort(-lg) if allowed[s]][:top_cards]:
            card = card_of[slot]
            with torch.no_grad():
                cells = self.policy.cell_logits(enc, torch.tensor([slot], device=self.device))[0].float().cpu().numpy()
            got: list[tuple[float, float]] = []
            for cell in np.argsort(-cells)[:400]:
                x, y = cell_xy(int(cell), self.grid)
                if card == "the_log" and self.log_guard:               # the same two rules as the model's own Log
                    if not log_has_target(reads.units, x * 18, y * 32, self.flying):
                        continue
                    y = max(y, log_aim_y(reads.units, x * 18, y * 32, self.flying, self.speed) / 32)
                x, y = snap_tap(card, x, y)
                if any(max(abs(x * 18 - gx), abs(y * 32 - gy)) < apart for gx, gy in got):
                    continue
                got.append((x * 18, y * 32))
                out.append(dict(card=card, slot=slot, cell=int(cell), x=x * 18, y=32 - y * 32, cost=self.costs[slot]))
                if len(got) == top_cells:
                    break
        return out

    def swap(self, d: dict, reads, opt: dict) -> dict:
        """``d`` (a play ``decide`` returned) with ``opt`` of ``options()`` in its place. A guard's "answered" stays only when the new card at its
        new place still answers that threat (``still``): otherwise the guard must be free to ask again."""
        x, y, pos = opt["x"] / 18, 1 - opt["y"] / 32, reads.hand.index(opt["card"])
        tx, ty = tap_point(opt["card"], x, y)
        keep = [f for f in self._pending[:-1] if getattr(f, "still", lambda *a: True)(opt["card"], opt["x"], 32 - opt["y"])]
        self._pending = keep + [lambda: self._slot_played(pos, opt["card"])]          # the last one is always the played slot
        out = {k: v for k, v in d.items() if k not in ("hog_tesla", "log_aim_from", "log_guard_blocked_cell")}
        out.update(slot=opt["slot"], cell=opt["cell"], card=opt["card"], hand_pos=pos, x=round(x, 4), y=round(y, 4), tap=[round(tx, 4), round(ty, 4)], swapped_from=[d["card"], d["x"], d["y"]])
        return out


# The Log rolls ~10 tiles from where it lands toward the enemy side, 3.9 tiles wide, and hits only ground units and
# buildings. Matches 2-9: of 54 Logs, 2 went at air-only swarms (5 Minions) and 13 at lanes with no enemy read at all.
LOG_HALF_W, LOG_RANGE, LOG_BACK = 2.5, 11.0, 1.0
# Match 14 (10 s and 76 s): two Wall Breakers walked under the Log. Frames: the Log shows as a translucent ghost from
# +0.5 s after the decision frame and only goes solid and rolls (away from me) at +1.2 s / +1.8 s (server confirm); the
# Breakers (2.2 tiles/s measured) were past it by then. So the Log goes LOG_BEHIND tiles on my side of where the deepest
# ground target in its path will be LOG_DELAY_S after the decision frame: its measured y + vy * LOG_DELAY_S, or for a unit
# with no measured velocity (just appeared, still deploying) its catalog speed / 60 tiles/s toward me. Never shallower
# than the model's spot, never past LOG_MAX_Y (short of my princess towers, y ~25.5).
# Match 15 (183 s): solid at +1.75 s again -> 1.9 s (the slowest of the three measured: 1.24 / ~1.8 / ~1.75 s).
LOG_BEHIND, LOG_SLIP, LOG_DELAY_S, LOG_MAX_Y = 0.5, 3.0, 1.9, 23.5


def log_aim_y(units, tx: float, ty: float, flying: dict, speed: Optional[dict] = None) -> float:
    """Tiles from the top to land the Log at (see LOG_DELAY_S). Targets: enemy ground units with |x - tx| <=
    LOG_HALF_W read from ``ty`` - LOG_RANGE to ``ty`` + LOG_SLIP. ``speed``: unit name -> catalog speed."""
    speed = speed or {}
    out = ty
    for u in units:
        y = u.y0 if u.y0 is not None else u.y * 32
        if u.side != 1 or flying.get(u.bab, False) or abs(u.x * 18 - tx) > LOG_HALF_W or \
                not ty - LOG_RANGE <= y <= ty + LOG_SLIP:
            continue
        v = u.vy if u.vy is not None and 0.0 <= u.vy <= MAX_SPEED else (speed.get(u.bab) or 0) / 60.0
        out = max(out, y + v * LOG_DELAY_S + LOG_BEHIND)
    return float(min(max(ty, LOG_MAX_Y), out))


def log_has_target(units, tx: float, ty: float, flying: dict) -> bool:
    """Is an ENEMY ground unit or building in the Log's path from tile (tx, ty) (tiles from the top-left)?"""
    return any(u.side == 1 and not flying.get(u.bab, False) and abs(u.x * 18 - tx) <= LOG_HALF_W
               and ty - LOG_RANGE <= u.y * 32 <= ty + LOG_BACK for u in units)


def open_lanes(frac, alive) -> list[str]:
    """My princess lanes that are down (their pockets are deployable for the opponent)."""
    return [lane for lane, i in (("L", 1), ("R", 2)) if not alive[i] or (frac[i] is not None and frac[i] <= 0)]


class FrameSaver:
    """Background thread: the latest phone frame as JPEG every 1 / fps seconds into ``out`` (validation data for the
    spell layer, research D8: 4 fps). File name = host monotonic ms, the same clock as the decision log's t_host."""

    def __init__(self, src, out: Path, fps: float = 4.0, quality: int = 90):
        import threading
        self.src, self.out, self.dt, self.q = src, Path(out), 1.0 / fps, quality
        self.out.mkdir(parents=True, exist_ok=True)
        self.stop_ev = threading.Event()
        self.n = 0
        self.th = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "FrameSaver":
        self.th.start()
        return self

    def _run(self) -> None:
        from PIL import Image
        from .capture import LinkLost
        last = None
        while not self.stop_ev.wait(self.dt):
            try:
                fr = self.src.latest()
            except LinkLost:                              # the main loop opens it again
                continue
            if fr is None or fr is last:
                continue
            last = fr
            try:
                Image.fromarray(fr.image).save(self.out / f"f_{int(time.monotonic() * 1000):012d}.jpg", quality=self.q)
            except OSError as e:
                print(f"frame saving stopped: {e}", flush=True)
                return
            self.n += 1

    def stop(self) -> None:
        self.stop_ev.set()
        self.th.join(timeout=2)


def my_casts(pol) -> list[tuple[float, str, float, float]]:
    """My accepted plays as (t_sec, card, x, y) for the spell layer's own-action subtraction."""
    card_of_slot = {sl: k for k, sl in pol.slot_of_bab.items()}
    return [(tk / 20.0, card_of_slot[sl], x, y) for tk, sl, x, y in pol.done]


def _spell_json(e) -> dict:
    return {"t": e.t, "x": round(e.x * 18, 2), "y": round(e.y * 32, 2), "side": e.side, "signal": e.signal,
            "cands": [c[0] for c in e.candidates][:5], "conf": e.conf,
            "detail": {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in e.detail.items()}}


def _jsonable(r) -> dict:
    out = asdict(replace(r, units=[replace(u, scores=None) for u in r.units]))
    row = lambda u: [u["bab"], u["side"], round(u["x"] * 18, 2), round(u["y"] * 32, 2), round(u["score"], 2)]
    out["held_units"] = [row(u) for u in out["units"] if u.get("held")]   # carried, not read: kept out of "units"
    out["units"] = [row(u) for u in out["units"] if not u.get("held")]
    return out


def barrel_threat(bw, opp, t: float, image, units, alive=(True,) * 6):
    """A Goblin / Skeleton Barrel to answer, or None. Looked for all match, whatever the tracked deck says: against the
    battle log no "complete" deck was fully right (33 of auto23/24, mean 4.5 of 8 cards) and 6 of 15 Goblin Barrel
    opponents were complete without it, so a deck gate would stop answering real barrels (2026-12-22). ``alive``: tower
    flags; a barrel on a lane whose princess is down flies to my King, and the answer went to the ruin (10 of 25 casts
    of auto24-27), so there the rule stays out."""
    if bw is None:
        return None
    from .barrel import PAIR_MIN_SCORE, THR
    if hasattr(bw, "min_pair"):                  # strict until their Goblin Barrel is seen, then sensitive
        bw.min_pair = THR if "goblin_barrel" in (opp.cycle.state().get("deck") or []) else PAIR_MIN_SCORE
    th = bw.update(t, image) or bw.skeleton_barrel(t, units)
    return None if th is not None and not alive[1 if getattr(th, "tower", "") == "L" else 2] else th


def make_namer(a, perc):
    """The enemy namer (pipeline.live.names), or None with ``--no-name-fix``."""
    if not a.name_fix:
        return None
    from .names import EnemyNamer
    return EnemyNamer(perc.units, perc.key_of)


def run_offline(a) -> int:
    from PIL import Image
    from .perception import Perception
    from .opp_plays import LiveOppElixir
    perc, pol, opp = Perception(XBOW30_BAB), LivePolicy(a.ckpt, tau=a.tau), LiveOppElixir()
    towers = TowerTracker(my_king_max=MY_KING_FULL)
    pol.lead_s = a.lead_s
    namer = make_namer(a, perc)
    clock = MatchClock()
    from .barrel import BarrelWatch
    bw = BarrelWatch(launch_rule=a.barrel_launch) if a.barrel_watch else None
    # record.py frames (frame_<i>_<ms>.png) or --save-frames JPEGs (f_<monotonic ms>.jpg)
    files = sorted(Path(a.frames).glob("frame_*.png")) or sorted(Path(a.frames).glob("f_*.jpg"))
    plays, standing, last_raw = 0, (True,) * 6, None
    with open(a.log, "w", encoding="utf-8") as log:
        for f in files[:: a.every]:
            now = int(f.stem.split("_")[-1]) / 1000.0
            img = np.asarray(Image.open(f).convert("RGB"))
            r = perc.read(img, standing=standing)
            if not r.in_battle:
                continue
            if last_raw is not None and r.t_sec < last_raw - 30:   # a new match in the same folder: fresh state
                pol.new_match()
                towers, standing = TowerTracker(my_king_max=MY_KING_FULL), (True,) * 6
                clock.reset()
                opp.reset()
                if namer is not None:
                    namer.reset()
                perc.reset_towers()
                if bw is not None:
                    bw.reset()
                r = perc.read(img, standing=standing)
            last_raw = r.t_sec
            r.t_sec = clock(r.t_sec, now)
            frac, alive = towers.update(r.tower_hp, now)
            standing = tuple(alive)
            pol.own_fix(r)
            renamed = namer.update(r.t_sec, r.units) if namer is not None else []
            oe = opp.update(r.t_sec, r.units, open_lanes(frac, alive)) if a.opp_counter else OPP_ELIXIR_PRIOR
            bt = barrel_threat(bw, opp, r.t_sec, img, r.units, alive)
            pol.lead(r)
            pol.coast(r, hold=a.coast)
            pol.show_own(r)
            d = pol.decide(r, frac, alive, oe, barrel=bt)
            if d["play"]:                                              # offline: every tap counts as confirmed
                pol.confirm()
                if bw is not None and d.get("rule") == "barrel":
                    bw.answered(r.t_sec)
            plays += int(d["play"])
            if d["play"] and d.get("rule"):
                print(f"   rule={d['rule']} threat={d.get('threat')}")
            if d.get("why") == "reserve":
                print(f"{f.name} t={r.t_sec:.1f} el={r.elixir} RESERVE blocked")
            log.write(json.dumps({"frame": f.name, "reads": _jsonable(r), "tower_frac": frac, "decision": d,
                                  "opp_cycle": opp.cycle.state(), **({"renamed": renamed} if renamed else {})}) + "\n")
            if d["play"]:
                pol.done.append((d["tick"], d["slot"], d["x"], d["y"]))   # offline: assume it took
            print(f"{f.name} t={r.t_sec} el={r.elixir} hand={r.hand} p={d['p_gate']:.2f} -> "
                  f"{('PLAY ' + d['card'] + ' @(%.2f,%.2f)' % (d['x'], d['y'])) if d['play'] else d['why']}")
    print(f"{plays} plays over {len(files[:: a.every])} frames -> {a.log}")
    return 0


def note_defence(t: float, rec: dict) -> None:
    if rec.get("would_swap"):
        print(f"t={t:.0f} defence v {rec['attack']}: {rec['model']} -> {rec['pick']} {'PLAYED' if rec['acted'] else '(logged only)'} {rec['ms']} ms", flush=True)


def run_live(a) -> int:
    from .capture import FrameSource, LinkLost, PhoneLink
    from .control import Controller, device_warp, load_device
    from .perception import Perception, to_ref
    from .scrcpy_link import ScrcpyLink
    from pipeline import obs_contract as OC
    from .opp_plays import LiveOppElixir
    from .spells import SpellInference
    perc, pol, opp, spells = Perception(XBOW30_BAB), LivePolicy(a.ckpt, tau=a.tau), LiveOppElixir(), SpellInference()
    pol.lead_s = a.lead_s
    namer = make_namer(a, perc)
    pol.log_guard = a.log_guard
    pol.threat_guard, pol.siege_reserve, pol.reserve = a.threat_guard, a.siege_reserve, a.reserve
    pol.wincon_guard = a.wincon_guard
    import queue
    cr_q: queue.Queue = queue.Queue()                    # battle-log thread -> main loop (the only log writer)
    clock = MatchClock()
    profile = load_device(a.device)
    warp = device_warp(profile, OC.load_deck("xbow30"))
    log = open(a.log, "a", encoding="utf-8")
    pool, defence = None, None
    if a.defence_check != "off":
        from .defence import DefenceCheck, SimPool, read_levels
        pool = SimPool(a.defence_workers, log=Path(a.log).with_suffix(".sim.err"))
        if pool.start():
            levels, tower = read_levels()
            defence = DefenceCheck(pool.ask, mode=a.defence_check, scope=a.defence_scope, lead_s=a.lead_s, levels=levels, tower_level=tower)
            print(f"defence check: {a.defence_check} ({a.defence_scope}), our levels {levels}, towers {tower}", flush=True)
        else:                                            # never a reason not to play
            print(f"defence check OFF: the simulator did not start ({pool.error})", flush=True)
    matches = 0
    with PhoneLink(lambda: ScrcpyLink(max_size=1280, control=not a.dry_run), FrameSource) as src:
        try:
            if src.wait_newer(0, timeout=10) is None:
                print("no frame from the phone within 10 s")
                return 2
            if src.stream_size != (720, 1280):
                print(f"stream is {src.stream_size}, expected 720x1280: run `adb shell wm size 720x1280` first")
                return 2
            ctl = Controller(src.send, lambda: src.stream_size, profile, warp)
            from .foreground import ForegroundWatch, OFFICIAL_PKG
            from .scrcpy_link import find_adb
            fg = ForegroundWatch(find_adb()).start()
            from .barrel import BarrelWatch
            bw = BarrelWatch(launch_rule=a.barrel_launch) if a.barrel_watch else None
            if not fg.official():
                print(f"foreground app is {fg.pkg!r}, not {OFFICIAL_PKG}: no taps until the official app is in front",
                      flush=True)
            saver = FrameSaver(src, a.save_frames, a.save_fps).start() if a.save_frames else None
            towers, in_match, last_battle, next_t = None, False, 0.0, 0.0
            standing = (True,) * 6          # the last tracker's alive flags: the unit reader masks only standing towers
            next_nav, idle_since, warned = 0.0, time.monotonic(), False
            from .menus import (BATTLE_TAP, CHEST_TAP, CLOSE_TAP, END_SCREENS, GIFT_TAP, NAUGHTY_TAP, NICE_TAP, STAY_TAP,
                                NavGate, frozen_result, ok_button, screen)
            nav, end_reads, new_reads, last_t, stale_warned, started = NavGate(), 0, 0, None, False, 0.0
            unsure = None                    # (record, decision) of a play whose confirmation the link loss cut off
            leave_by = None

            def end_match(why: str) -> bool:
                """Close the running match; True when it was the last one asked for."""
                nonlocal in_match, standing, matches
                in_match, standing = False, (True,) * 6
                matches += 1
                nav.match_over()
                print(f"match {matches} over ({why})", flush=True)
                log.write(json.dumps({"event": "match_end", "n": matches, "why": why, "time": time.time()}) + "\n")
                log.flush()
                if a.cr_tag:                             # official battle log: real result, mode, opponent deck
                    import threading
                    from .cr_api import pull_after_match
                    threading.Thread(target=pull_after_match, args=(a.cr_tag, cr_q), daemon=True).start()
                return bool(a.matches and matches >= a.matches)

            print("auto-queue: OK on the result screen, Battle on the menu" if a.auto_queue
                  else "waiting for a match (start it on the phone) ...", flush=True)
            while True:
                try:
                    now = time.monotonic()
                    if now < next_t:
                        time.sleep(min(0.02, next_t - now))
                        continue
                    next_t = now + a.decide_every
                    fr = src.latest()
                    if fr is None:
                        continue
                    r = perc.read(fr.image, standing=standing)
                    if r.in_battle and frozen_result(fr.image, r.elixir):
                        r.in_battle = False
                    scr = None if r.in_battle else screen(fr.image)
                    end_reads = end_reads + 1 if scr in END_SCREENS else 0
                    if in_match and not r.in_battle:         # only its own end screen ends a match: the timer can be hidden
                        why = (f"{scr} screen" if end_reads >= 2 else
                               f"no timer for {a.end_after_s:.0f} s" if now - last_battle > a.end_after_s else None)
                        if why and end_match(why):
                            if not a.auto_queue:
                                return 0
                            leave_by = now + LEAVE_S         # the last match: clear its screens first, back to the menu
                    if leave_by is not None and (scr == "menu" or now > leave_by):
                        return 0
                    if in_match and r.in_battle and last_t is not None and now - started > NEW_MATCH_BACK_S \
                            and r.t_sec < min(last_t - NEW_MATCH_BACK_S, NEW_MATCH_MAX_S):
                        new_reads += 1                       # the clock went back: the next match is on already
                        if new_reads < 3:
                            continue
                        if end_match("the clock started again"):
                            return 0
                    if r.in_battle:
                        new_reads = 0
                        age = time.perf_counter() - fr.t_host
                        if age > STALE_S:                    # frozen video: a tap now would be blind
                            if not stale_warned:
                                stale_warned = True
                                print(f"video frozen for {age:.0f} s in a battle: no taps", flush=True)
                            if age > STALE_REOPEN_S:
                                raise LinkLost(f"no new frame for {age:.0f} s")
                            continue
                        stale_warned = False
                    if scr is not None and a.auto_queue and now >= next_nav and fg.official():
                        more = not a.matches or matches + int(in_match) < a.matches
                        act = None
                        if scr == "leave_popup":                   # never leave the Gift Tokens round: Stay
                            act, tap, wait = "Stay", STAY_TAP, 1.5
                        elif scr == "gift_pick" and a.gift_pick != "skip":   # operator's choice, inside the 6 s window
                            act, tap, wait = a.gift_pick.capitalize(), (NAUGHTY_TAP if a.gift_pick == "naughty"
                                                                        else NICE_TAP), 2.0
                        elif scr in ("gift_close", "gift_add"):     # Close / "Add to tree" (same spot)
                            act, tap, wait = ("Close" if scr == "gift_close" else "Add to tree"), CLOSE_TAP, 1.5
                        elif scr == "chest":                         # free reward after a win: roll, open, dismiss
                            act, tap, wait = "open", CHEST_TAP, 1.2
                        elif scr == "result" and not nav.done("gift box") and a.gift_pick != "skip":   # pick the gift first
                            act, tap, wait = "gift box", GIFT_TAP, 1.0
                        elif scr == "result":
                            act, tap, wait = "OK", ok_button(fr.image), 3.0
                        elif scr == "menu" and more and not in_match:
                            act, tap, wait = "Battle", BATTLE_TAP, 6.0
                        was = nav.stopped
                        if act is not None and nav.allow(scr, act):
                            ctl.tap_frame(*tap)
                            next_nav, idle_since, warned = now + wait, now, False
                            print(f"auto-queue: {scr} -> tap {act}", flush=True)
                            log.write(json.dumps({"event": "nav", "screen": scr, "tap": act, "time": time.time()}) + "\n")
                            log.flush()
                        elif nav.stopped and not was:
                            shot = Path(a.log).with_suffix(f".nav_stop_{int(time.time())}.png")
                            from PIL import Image
                            Image.fromarray(fr.image).save(shot)
                            print(f"auto-queue STOPPED: {nav.stopped}; screen saved to {shot}", flush=True)
                            log.write(json.dumps({"event": "nav_stopped", "why": nav.stopped, "shot": str(shot),
                                                  "time": time.time()}) + "\n")
                            log.flush()
                        elif now - idle_since > 120 and not warned:
                            warned = True
                            print("auto-queue: no battle, menu or result screen for 120 s (popup?) -- waiting", flush=True)
                    if not r.in_battle:
                        while not cr_q.empty():                  # results of the battle-log thread (written here: one writer)
                            ev = cr_q.get()
                            print(f"battlelog: {ev.get('summary') or ev.get('error')}", flush=True)
                            log.write(json.dumps({k: v for k, v in ev.items() if k != "summary"}) + "\n")
                            log.flush()
                        continue
                    last_battle = idle_since = now
                    if not in_match:
                        started, unsure = now, None
                        nav.match_started()
                        in_match, towers = True, TowerTracker(my_king_max=MY_KING_FULL, late_start=r.t_sec > LATE_START_S)
                        pol.new_match()
                        if defence is not None:
                            defence.new_match()
                        if bw is not None:
                            bw.reset()
                        opp.reset()
                        if namer is not None:
                            namer.reset()
                        spells.reset()
                        clock.reset()
                        perc._last_cards = None
                        perc.reset_towers()
                        print("match started", flush=True)
                        log.write(json.dumps({"event": "match_start", "time": time.time()}) + "\n")
                        standing = (True,) * 6
                        # review 2026-12-21: the first read of a match used the last match's tower heights and card memory
                        # and seeded the new tracker's max; read this frame again on the fresh state
                        r = perc.read(fr.image, standing=standing)
                        if not r.in_battle:
                            continue
                    r.t_sec = clock(r.t_sec, now)                        # continuous match time for every consumer
                    last_t = clock.shown                                 # the confirmed clock: one misread must not start a "new match"
                    if unsure is not None:                               # the link broke while this play was being confirmed
                        (urec, ud), unsure = unsure, None
                        upos = ud["hand_pos"]
                        took = r.hand[upos] != ud["card"] and sum(c is not None for j, c in enumerate(r.hand) if j != upos) >= 2
                        urec.update(accepted=took, link_lost=True)
                        if took:
                            if defence is not None:
                                defence.played()
                            pol.done.append((ud["tick"], ud["slot"], ud["x"], ud["y"]))
                            pol.confirm()
                            if bw is not None and ud.get("rule") == "barrel":
                                bw.answered(r.t_sec)
                        else:
                            pol._pending, pol.played = [], []
                        log.write(json.dumps(urec) + "\n")
                        log.flush()
                    frac, alive = towers.update(r.tower_hp, now)
                    standing = tuple(alive)
                    pol.own_fix(r)
                    renamed = namer.update(r.t_sec, r.units) if namer is not None else []
                    oe = opp.update(r.t_sec, r.units, open_lanes(frac, alive)) if a.opp_counter else OPP_ELIXIR_PRIOR
                    sp = spells.update(r.t_sec, r.units, r.tower_hp[:3], my_casts(pol))
                    bt = barrel_threat(bw, opp, r.t_sec, fr.image, r.units, alive)
                    led = pol.lead(r)                                   # after the counter / spells: they track measured
                    n_held = pol.coast(r, hold=a.coast)
                    n_own = pol.show_own(r)
                    d, drec = pol.decide(r, frac, alive, oe, barrel=bt), None
                    if defence is not None and pool.error:                # say so once and go on without it
                        print(f"defence check OFF: {pool.error}", flush=True)
                        log.write(json.dumps({"event": "defence_off", "error": pool.error, "time": time.time()}) + "\n")
                        defence = None
                    review_late = False
                    if defence is not None:
                        defence.watch(now, r.units, frac, alive)
                        review_late = not (defence.may_act or a.dry_run)  # it can only log: the tap goes first
                        if not review_late:
                            opt, drec = defence.review(now, d, lambda: pol.options(r))
                            if opt is not None:
                                d = pol.swap(d, r, opt)
                    rec = {"spells": [_spell_json(e) for e in sp], "lead": led, "held": n_held, "own_shown": n_own, "t_host": round(now, 3), "frame": fr.index, "reads": _jsonable(r), "tower_frac": frac,
                           "decision": d, "opp_cycle": opp.cycle.state(),
                           "opp_plays": [[p.t_sec, p.card, p.cost] for p in opp.detector.plays[-3:]]}
                    if drec is not None:
                        rec["defence"] = drec
                        note_defence(r.t_sec, drec)
                    if renamed:
                        rec["renamed"] = renamed                         # [read name, name used]
                    if d["play"] and not a.dry_run and not fg.official():
                        rec["foreground_block"] = fg.pkg                 # decided, never tapped: not the official app
                        pol._pending = []
                        print(f"t={r.t_sec:.0f} not tapping: foreground {fg.pkg!r}", flush=True)
                    elif d["play"] and not a.dry_run:
                        pos = d["hand_pos"]
                        unsure = (rec, d)
                        card_px, cell_px = ctl.play(pos, *d["tap"])
                        if review_late:
                            _, drec = defence.review(now, d, lambda: pol.options(r))
                            if drec is not None:
                                rec["defence"] = drec
                                note_defence(r.t_sec, drec)
                        rec.update(card_px=card_px, cell_px=cell_px)
                        ok = False
                        t_end = time.monotonic() + a.confirm_s
                        while time.monotonic() < t_end:
                            time.sleep(0.1)
                            f2 = src.latest()
                            if f2 is None or f2.index == fr.index:
                                continue
                            h2, _, _ = perc.read_cards(to_ref(f2.image))
                            # a played card's slot reads BLANK for ~1.3 s before the next card slides in (auto25 frames,
                            # 4 plays), so blank is the accept signal; a whole-hand blank read is not (review 2026-12-21)
                            others = sum(h2[j] is not None for j in range(len(h2)) if j != pos)
                            if h2[pos] != d["card"] and others >= 2:
                                ok = True
                                rec["confirm_hand"] = list(h2)
                                break
                        rec["accepted"], unsure = ok, None
                        if not ok:
                            pol.played = []                              # it may have landed late: the cycle count is no longer known
                        if ok:
                            if defence is not None:
                                defence.played()
                            pol.done.append((d["tick"], d["slot"], d["x"], d["y"]))
                            pol.confirm()
                            if bw is not None and d.get("rule") == "barrel":
                                bw.answered(r.t_sec)
                        next_t = time.monotonic() + a.decide_every
                    elif d["play"]:                                      # dry run: as if the tap took
                        pol.confirm()
                        if defence is not None:
                            defence.played()
                        if bw is not None and d.get("rule") == "barrel":
                            bw.answered(r.t_sec)
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    if d["play"]:
                        print(f"t={r.t_sec:.0f} el={r.elixir} p={d['p_gate']:.2f} PLAY {d['card']} @({d['x']:.2f},"
                              f"{d['y']:.2f}){'' if a.dry_run else (' ok' if rec.get('accepted') else ' UNCONFIRMED')}",
                              flush=True)
                except LinkLost as e:                                # keep the match state, open the link again
                    print(f"phone link lost ({e}); opening it again", flush=True)
                    log.write(json.dumps({"event": "link_lost", "error": str(e), "time": time.time()}) + "\n")
                    log.flush()
                    if unsure is None:
                        pol._pending = []                            # nothing was tapped: no guard has been answered
                    # else: the card was tapped; the first read after the reopen says whether it left the hand
                    src.reopen(sleep=time.sleep)
                    print("phone link is back", flush=True)
        except KeyboardInterrupt:
            print("stopped")
        finally:
            if a.save_frames and "saver" in locals() and saver is not None:
                saver.stop()
                print(f"saved {saver.n} frames -> {a.save_frames}", flush=True)
            if pool is not None:
                pool.close()
            log.close()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--defence-check", choices=("off", "shadow", "on", "alternate", "coin"), default="off",
                    help="before a play is tapped while an enemy is on our side, simulate the model's own alternatives (pipeline.live.defence): shadow = log only, "
                         "on = swap when clearly better, alternate = on in odd matches, shadow in even ones, coin = each swap on the toss of a coin")
    ap.add_argument("--defence-scope", choices=("lone", "board"), default="board", help="board (default): every play while an enemy is on our side; lone: only the first answer to a lone Hog Rider, Princess, Battle Ram or Royal Hogs")
    ap.add_argument("--defence-workers", type=int, default=4)
    ap.add_argument("--ckpt", type=Path, default=Path("models/gen_sweep_d256x4_s0.pt"),
                    help="live policy: the d256x4 generalist (owner, 2026-12-22). The X-Bow fine-tune "
                         "gen_ft_gen_d256x6_e12_s0_s0.pt ties it under realistic reader noise in the sim and spends more "
                         "at low elixir on recorded live states")
    ap.add_argument("--tau", type=float, default=0.65,
                    help="gate threshold (0.65: the setting d256x4 played live up to auto24)")
    ap.add_argument("--decide-every", type=float, default=0.5)
    ap.add_argument("--confirm-s", type=float, default=1.2)
    ap.add_argument("--end-after-s", type=float, default=60.0,
                    help="a match with no timer and no end screen for this long is over")
    ap.add_argument("--matches", type=int, default=1, help="stop after this many matches (0 = run until Ctrl-C)")
    ap.add_argument("--device", default="mi9se_720x1280")
    ap.add_argument("--dry-run", action="store_true", help="decide and log, never tap")
    ap.add_argument("--lead-s", type=float, default=LEAD_S,
                    help="move enemy units this many seconds along their velocity before the policy sees them (0 = off)")
    ap.add_argument("--no-log-guard", dest="log_guard", action="store_false",
                    help="let the model play The Log with no enemy ground unit in its path")
    ap.add_argument("--auto-queue", action="store_true",
                    help="tap OK on the result screen, open reward chests and tap Battle on the main menu (official app "
                         "only) between matches")
    ap.add_argument("--cr-tag", default=None,
                    help="player tag: pull the official battle log after each match (key: ~/.config/clashai/cr_api_key)")
    ap.add_argument("--gift-pick", choices=("naughty", "nice", "skip"), default="naughty",
                    help="Gift Tokens 'Naughty or Nice?' after a match (operator's choice 2026-12-21: naughty)")
    ap.add_argument("--no-barrel-watch", dest="barrel_watch", action="store_false",
                    help="do not run the Goblin Barrel in-flight detector (models/flight/barrel_v1)")
    ap.add_argument("--no-barrel-launch", dest="barrel_launch", action="store_false",
                    help="old barrel threshold (0.65, 0.5 once their Goblin Barrel is seen) instead of the launch rule: "
                         "weak sightings count only after one leaving the enemy King tower (barrel.py LAUNCH_*)")
    ap.add_argument("--no-wincon-guard", dest="wincon_guard", action="store_false",
                    help="do not force an early Tesla / answer at an approaching Balloon, Hog, Giant, ...")
    ap.add_argument("--no-threat-guard", dest="threat_guard", action="store_false",
                    help="do not force an answer card at an enemy X-Bow / Mortar near the river")
    ap.add_argument("--no-siege-reserve", dest="siege_reserve", action="store_false",
                    help="do not keep 4 elixir back once the opponent has shown a siege card")
    ap.add_argument("--reserve", type=float, default=0.0,
                    help="elixir to keep back on every non-defensive play from the start (0 = off)")
    ap.add_argument("--no-name-fix", dest="name_fix", action="store_false",
                    help="name enemy units from one read, not from their whole track and the opponent's cards seen so far "
                         "(pipeline.live.names; on by default since 2026-12-22, owner)")
    ap.add_argument("--no-coast", dest="coast", action="store_false",
                    help="do not hold an enemy detection through one missed read")
    ap.add_argument("--save-frames", type=Path, default=None, help="also save phone frames (JPEG) here, for labelling")
    ap.add_argument("--save-fps", type=float, default=4.0)
    ap.add_argument("--no-opp-counter", dest="opp_counter", action="store_false",
                    help="feed the fixed opponent-elixir prior instead of the screen counter")
    ap.add_argument("--frames", type=Path, default=None, help="offline: run on record.py frames instead of the phone")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--log", type=Path, default=Path("live_decisions.jsonl"))
    a = ap.parse_args(argv)
    return run_offline(a) if a.frames else run_live(a)


if __name__ == "__main__":
    raise SystemExit(main())
