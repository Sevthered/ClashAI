"""Better names for enemy detections (on by default; agent ``--no-name-fix`` = off).

The unit detector scores ~110 unit names at every spot and the reader keeps the top one of each read, so a Skeleton
is a "bat" on one read and a "guard" on the next. An opponent has 8 cards, about 6-10 unit names. ``EnemyNamer`` picks

    name = argmax_u  sum over the unit's track of DECAY^age * (log(score_u + EPS) - GAMMA * log(background_u + EPS))
                     + log(BASE * (how common u is among opponents) + share of this match's evidence for u)

from this and earlier reads only; background_u = the mean score of u where something else is on top (a few names score a
little everywhere). Against official decks (battle log, research/2026-12-22-unit-names; settings chosen on auto23): right
names 67% -> 83% on auto24 and 70% -> 83% on auto23; 2% of all detections turn from right to wrong. A learned correction of the
detector's confusions was tried and dropped: on opponents it was not trained on it was worse than no change.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

FREQ = Path(__file__).with_name("opp_card_freq.json")     # opponents' cards in the battle log (build_freq)
BACKGROUND = Path(__file__).with_name("unit_background.json")   # unit -> background score, auto23 (research cache)
BASE, EPS, DECAY, GAMMA = 0.02, 0.02, 0.8, 0.75
VOTES = 6                       # a track counts as deck evidence for its first VOTES reads (a long-lived unit is one card)
EVIDENCE_MIN = 3.0              # evidence below this many units stays weak against the popularity prior
DECK_MAX = 2.5                  # deck evidence outweighs one read by at most e^DECK_MAX: a clear new unit keeps its name
TRACK_S = 1.6                   # seconds a track survives unread
STEP_R, STEP_V = 1.0, 2.0       # a unit is looked for within STEP_R + STEP_V * dt tiles
LOOK_W = 1.5                    # tiles of distance that a completely different score pattern is worth


def build_freq(battlelog: Path) -> dict:
    """Card counts over the opponents of a battle log (``cr_api`` jsonl); no player data."""
    import re
    from .perception import game_data
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower().replace("the log", "log").replace("the_log", "log"))
    card = {norm(c): c for c in game_data()["cards"]}
    n, out = 0, {}
    for line in open(battlelog, encoding="utf-8"):
        d = json.loads(line)
        if d.get("opponent"):
            n += 1
            for c in d["opponent"][0]["cards"]:
                k = card.get(norm(c["name"]))
                if k:
                    out[k] = out.get(k, 0) + 1
    return {"opponents": n, "cards": dict(sorted(out.items()))}


def unit_share(units: Sequence[str], freq: dict) -> np.ndarray:
    """Expected number of an opponent's cards that make each unit (smoothed), from ``build_freq``'s counts."""
    from .perception import game_data
    cards = game_data()["cards"]
    c = np.full(len(units), 0.5)
    ix = {u: i for i, u in enumerate(units)}
    for k, v in freq["cards"].items():
        for u in set(cards[k].get("units") or []):
            if u in ix:
                c[ix[u]] += v
    return c / (freq["opponents"] + 1.0)


class EnemyNamer:
    def __init__(self, units: Sequence[str], key_of: dict, freq: dict | None = None,
                 background: dict | None = None):
        self.units, self.key_of = list(units), key_of
        share = unit_share(self.units, freq or json.loads(FREQ.read_text(encoding="utf-8")))
        self.base = BASE * share / share.mean()
        bg = background or json.loads(BACKGROUND.read_text(encoding="utf-8"))
        self.offset = GAMMA * np.log(np.array([bg.get(u, 0.0) for u in self.units]) + EPS)
        self.reset()

    def reset(self) -> None:
        """A new match: another deck."""
        self.tracks: list[dict] = []
        self.evidence = np.zeros(len(self.units))

    def update(self, t: float, detections: Sequence) -> list[tuple[str, str]]:
        """In place: ``bab`` / ``key`` of each ENEMY detection that carries ``scores``. Call once per read, after the
        own-unit fix and before anything that uses names. -> [(old name, new name)] of the renamed ones."""
        det = [d for d in detections if d.side == 1 and d.scores is not None]
        old = [x for x in self.tracks if 0 <= t - x["t"] <= TRACK_S]
        P = [np.asarray(d.scores, np.float64) for d in det]
        cand = []
        for i, d in enumerate(det):
            for k, x in enumerate(old):
                dist = float(np.hypot(d.x * 18 - x["x"], d.y * 32 - x["y"]))
                if dist <= STEP_R + STEP_V * max(t - x["t"], 0.5):
                    like = float(P[i] @ x["p"] / (np.linalg.norm(P[i]) * np.linalg.norm(x["p"]) + 1e-9))
                    cand.append((dist + LOOK_W * (1 - like), i, k))
        link, used = {}, set()
        for _, i, k in sorted(cand):
            if i not in link and k not in used:
                link[i] = k
                used.add(k)
        prior = np.log(self.base + self.evidence / max(float(self.evidence.sum()), EVIDENCE_MIN))
        prior = np.maximum(prior, prior.max() - DECK_MAX)
        new, renamed = [], []
        for i, d in enumerate(det):
            x = old[link[i]] if i in link else None
            acc = np.log(P[i] + EPS) - self.offset + (DECAY * x["acc"] if x else 0.0)
            s = acc + prior
            seen = x["seen"] if x else 0
            if seen < VOTES:
                w = np.exp(s - s.max())
                self.evidence += w / w.sum() * float(P[i].max()) / VOTES
            new.append(dict(t=t, x=d.x * 18, y=d.y * 32, p=P[i], acc=acc, seen=seen + 1))
            name = self.units[int(np.argmax(s))]
            if name != d.bab:
                renamed.append((d.bab, name))
                d.bab, d.key = name, self.key_of.get(name)
        self.tracks = new + [x for k, x in enumerate(old) if k not in used]
        return renamed
