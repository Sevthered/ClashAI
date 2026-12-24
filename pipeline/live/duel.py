"""Two phones, one friendly battle, scripted: phone A plays one attack on a fixed tile, phone B answers with a fixed card on a fixed tile a fixed time later.
Measures what the REAL game does with a placement the simulator recommends (research/2026-12-24-placement-sweep).

    .venv/bin/python -m pipeline.live.duel --attacker SERIAL_A --defender SERIAL_B --attack hog_rider@3,17 \\
        --attack-deck hog_rider,zap,the_log,arrows,... --tests "tesla@8,11+1.0;tesla@9,11+1.0;none" --log data/live_logs/duel1.jsonl

Both accounts are the operator's; the operator starts the friendly battle. Taps go out only while the official client is in front on BOTH phones.

Tiles are the simulator's, in the DEFENDER's frame: column 0-17 from the left, row 0 = the defender's back line, 17 = the first row beyond the river. A troop goes
to the centre of its tile, a building of CORNER_CARDS onto the corner with those numbers. ``+1.0``: seconds between the two taps; both plays then wait the same
server delay, so the landings are as far apart as the taps.

A trial starts when both cards are ready, the board has been empty for CLEAR_S and both towers of that lane stand. Between trials each side casts its other cards
(spells only: they leave nothing on the board) into its own empty back corner to get the card back."""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

CLEAR_S, WATCH_S, MIN_WATCH_S, CYCLE_GAP_S = 1.0, 20.0, 7.0, 1.6
DUMP = (16, 2)                      # a cycle spell's tile in its own caster's frame: back corner of the other lane


@dataclass(frozen=True)
class Play:
    card: str
    x: int
    y: int
    delay: float = 0.0


def parse_play(text: str) -> Optional[Play]:
    """``tesla@8,11+1.0`` -> Play; ``none`` -> None (the attack is left alone)."""
    text = text.strip()
    if text == "none":
        return None
    m = re.fullmatch(r"([a-z_0-9]+)@(\d+),(\d+)(?:\+(\d+(?:\.\d+)?))?", text)
    if not m or not (0 <= int(m[2]) <= 17 and 0 <= int(m[3]) <= 31):
        raise ValueError(f"cannot read play {text!r}: card@column,row+delay")
    return Play(m[1], int(m[2]), int(m[3]), float(m[4] or 0.0))


def board_point(card: str, x: int, y: int, mirrored: bool = False) -> tuple[float, float]:
    """Defender-frame tile -> tap point on the player's own screen board (0..1, y from the top). ``mirrored``: the attacker, who sees the board turned round."""
    from .agent import CORNER_CARDS, tap_point
    c = 0.0 if card in CORNER_CARDS else 0.5
    nx, ny = (x + c) / 18, 1 - (y + c) / 32
    if mirrored:
        nx, ny = 1 - nx, 1 - ny
    return tap_point(card, nx, ny)


@dataclass
class Duel:
    """The plan without any phone: ``step(now, attacker reads, defender reads)`` -> plays to tap now, [(side, card, hand position, board x, board y)]."""
    attack: Play
    tests: Sequence[Optional[Play]]
    attack_spells: frozenset
    defend_spells: frozenset
    n: int = 0
    state: str = "prepare"
    clear_since: Optional[float] = None
    t0: float = 0.0
    answered: Optional[float] = None
    before: Optional[list] = None
    cycled: dict = field(default_factory=lambda: {"A": -9.0, "D": -9.0})
    done: list = field(default_factory=list)
    seen: list = field(default_factory=list)

    @property
    def test(self) -> Optional[Play]:
        return self.tests[self.n % len(self.tests)]

    @staticmethod
    def _ready(r, card: str) -> Optional[int]:
        return next((i for i, c in enumerate(r.hand) if c == card and r.ready[i]), None)

    def _cycle(self, side: str, r, want: Optional[str], spells: frozenset, now: float) -> list:
        if want is None or want in r.hand or now - self.cycled[side] < CYCLE_GAP_S:
            return []
        i = next((i for i, c in enumerate(r.hand) if c in spells and r.ready[i]), None)
        if i is None:
            return []
        self.cycled[side] = now
        return [(side, r.hand[i], i, (DUMP[0] + .5) / 18, 1 - (DUMP[1] + .5) / 32)]

    def step(self, now: float, a, d) -> list:
        lane = 1 if self.attack.x < 9 else 2                          # tower_hp order: K, L, R (mine), then the enemy's
        t = self.test
        if self.state == "prepare":
            self.clear_since = None if d.units or a.units else (self.clear_since if self.clear_since is not None else now)
            hp = d.tower_hp[lane]
            ia = self._ready(a, self.attack.card); idf = self._ready(d, t.card) if t else -1
            if ia is not None and idf is not None and hp and self.clear_since is not None and now - self.clear_since >= CLEAR_S \
                    and now - max(self.cycled.values()) >= CLEAR_S:
                self.state, self.t0, self.answered, self.before, self.seen = "watch", now, None, list(d.tower_hp), []
                return [("A", self.attack.card, ia, *board_point(self.attack.card, self.attack.x, self.attack.y, mirrored=True))]
            return self._cycle("A", a, self.attack.card, self.attack_spells, now) + self._cycle("D", d, t.card if t else None, self.defend_spells, now)
        age = now - self.t0
        self.seen.append((round(age, 2), [[u.bab, u.side, round(u.x * 18, 1), round(32 - u.y * 32, 1)] for u in d.units], list(d.tower_hp)))
        if t is not None and self.answered is None and age >= t.delay:
            i = next((i for i, c in enumerate(d.hand) if c == t.card), None)
            if i is not None:
                self.answered = age
                return [("D", t.card, i, *board_point(t.card, t.x, t.y))]
        enemy = [s for s in self.seen if any(u[1] == 1 for u in s[1])]
        gone = enemy and age - enemy[-1][0] >= 2.0 and age >= MIN_WATCH_S
        if gone or age >= WATCH_S:
            self._finish(lane, bool(enemy))
        return []

    def _finish(self, lane: int, appeared: bool) -> None:
        t, hps = self.test, [s[2][lane] for s in self.seen if s[2][lane] is not None]
        own = t and next((s[0] for s in self.seen if any(u[1] == 0 and abs(u[2] - t.x) < 1.6 and abs(u[3] - t.y) < 1.6 for u in s[1])), None)
        self.done.append(dict(trial=self.n + 1, attack=vars(self.attack), answer=t and vars(t), answered_after=self.answered, own_first_seen=own,
                              enemy_first_seen=next((s[0] for s in self.seen if any(u[1] == 1 for u in s[1])), None),
                              hp_before=self.before[lane], hp_after=min(hps[-5:]) if hps else None,
                              damage=self.before[lane] - min(hps[-5:]) if hps else None,
                              valid=bool(appeared and (t is None or self.answered is not None and self.answered - t.delay < .15)), seen=self.seen))
        self.n += 1; self.state, self.clear_since = "prepare", None


def spells_of(deck: Sequence[str]) -> frozenset:
    """The deck's cards that leave no unit behind (BuildABot's card table)."""
    from .perception import game_data
    cards = game_data()["cards"]
    return frozenset(c for c in deck if not cards[c].get("units"))


def check_deck(name: str, deck: Sequence[str], wanted: set) -> frozenset:
    """Never-cycled cards sit in the hand for good: with 4 of them the wanted card may never come back."""
    if len(set(deck)) != 8 or not wanted <= set(deck):
        raise ValueError(f"{name}: need 8 different cards that include {sorted(wanted)}")
    spells = spells_of(deck) - wanted
    stuck = set(deck) - spells - wanted
    if len(stuck) + len(wanted) > 4:
        raise ValueError(f"{name}: {sorted(stuck)} leave units on the board, so they are never played; with {sorted(wanted)} that is more than 4 cards. Use more spells")
    return spells


class Phone:
    def __init__(self, serial: str, device: str, deck: Sequence[str]):
        from pipeline import obs_contract as OC
        from .capture import FrameSource, PhoneLink
        from .control import Controller, device_warp, load_device
        from .foreground import ForegroundWatch
        from .perception import Perception
        from .scrcpy_link import ScrcpyLink, find_adb
        self.serial, self.perc = serial, Perception(deck)
        self.src = PhoneLink(lambda: ScrcpyLink(serial=serial, max_size=1280), FrameSource)
        prof = load_device(device); self.warp = device_warp(prof, OC.load_deck("xbow30"))
        self.ctl = Controller(self.src.send, lambda: self.src.stream_size, prof, self.warp)
        self.fg = ForegroundWatch(find_adb(), serial=serial).start()

    def read(self):
        f = self.src.latest()
        return None if f is None or time.perf_counter() - f.t_host > 0.6 else self.perc.read(f.image)


def main(argv=None) -> int:
    from .agent import XBOW30_BAB
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attacker", required=True); ap.add_argument("--defender", required=True)
    ap.add_argument("--attacker-device", default="mi9se_720x1280"); ap.add_argument("--defender-device", default="mi9se_720x1280")
    ap.add_argument("--attack", type=parse_play, required=True); ap.add_argument("--tests", required=True, help="separated by ;")
    ap.add_argument("--attack-deck", required=True); ap.add_argument("--defend-deck", default=",".join(XBOW30_BAB))
    ap.add_argument("--log", required=True); ap.add_argument("--dry-run", action="store_true", help="read both phones, tap nothing")
    a = ap.parse_args(argv)
    from concurrent.futures import ThreadPoolExecutor
    tests = [parse_play(t) for t in a.tests.split(";")]
    ad, dd = a.attack_deck.split(","), a.defend_deck.split(",")
    duel = Duel(a.attack, tests, check_deck("attack deck", ad, {a.attack.card}), check_deck("defend deck", dd, {t.card for t in tests if t}))
    A, D = Phone(a.attacker, a.attacker_device, ad), Phone(a.defender, a.defender_device, dd)
    started, last = False, 0.0
    with A.src, D.src, ThreadPoolExecutor(2) as pool, open(a.log, "a", encoding="utf-8") as log:
        print("waiting for the friendly battle (start it on the phones) ...", flush=True)
        while True:
            ra, rd = pool.map(lambda p: p.read(), (A, D)); now = time.monotonic()
            if ra is None or rd is None or not (ra.in_battle and rd.in_battle):
                if started and now - last > 12:
                    print(f"battle over: {len(duel.done)} trials -> {a.log}"); return 0
                time.sleep(0.05); continue
            started, last, n = True, now, len(duel.done)
            plays = duel.step(now, ra, rd)
            if plays and not (A.fg.official() and D.fg.official()):
                print(f"not tapping: in front are {A.fg.pkg!r} and {D.fg.pkg!r}", flush=True)
                duel.state, duel.clear_since = "prepare", None; time.sleep(1); continue
            for side, card, i, x, y in plays:
                if not a.dry_run:
                    (A if side == "A" else D).ctl.play(i, x, y)
                print(f"{side} {card} hand {i} -> ({x * 18:.1f}, {32 - y * 32:.1f}) on its own screen", flush=True)
            for t in duel.done[n:]:
                log.write(json.dumps(t) + "\n"); log.flush()
                print(f"trial {t['trial']}: {t['answer'] and (t['answer']['card'], t['answer']['x'], t['answer']['y'])} damage {t['damage']} valid {t['valid']}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
