"""Reader detections vs enemy badges. ``load(READS_DIR, BADGES.pkl)`` -> per match, per read: enemy detections as the
policy gets them (own_fix applied, spells / classless dropped, before coast), badges, and the assignment."""
import copy, pickle, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline import obs_contract as OC
from pipeline.live import agent as A
from pipeline.live.perception import game_data
THR, TOL = 0.72, 48.0                 # badge score; px from the expected badge -> foot offset
PX = lambda x, y: (65.5 + 32.56 * x * 18, 155.7 + 26.23 * y * 32)


def load(reads, badges):
    B, gd = pickle.load(open(badges, "rb")), game_data()
    me = SimpleNamespace(units_of={c: set(gd["cards"][c].get("units") or []) for c in A.XBOW30_BAB},
                         slot_of_bab={c: i for i, c in enumerate(A.XBOW30_BAB)}, done=[])
    M = {}
    for p in sorted(Path(reads).glob("*.pkl")):
        rows, me.done, clock = [], [], A.MatchClock()
        for i, r in enumerate(pickle.loads(p.read_bytes())):
            q = copy.deepcopy(r["reads"]); q.t_sec = clock(q.t_sec, r["host"]); raw = [d.side for d in q.units]
            A.LivePolicy.own_fix(me, q)
            det = [(d.bab, *PX(d.x, d.y), d.score, s0 != d.side) for d, s0 in zip(q.units, raw) if d.side == 1 and d.key is not None
                   and not OC.vocab.is_spell(OC._fold_evo(d.key))]
            mine = [(d.bab, *PX(d.x, d.y), d.score) for d in q.units if d.side == 0]
            rows.append(dict(t=q.t_sec, host=r["host"], det=det, mine=mine, bad=[b for b in B[(p.stem, i)] if b[2] >= THR]))
            L = r["log"]["decision"]
            if r["log"].get("accepted"):
                me.done.append((L["tick"], me.slot_of_bab[L["card"]], L["x"], L["y"]))
        M[p.stem] = rows
    # expected badge -> foot offset per unit name, from reads with one detection and one badge
    off = defaultdict(list)
    for rows in M.values():
        for r in rows:
            if len(r["det"]) == len(r["bad"]) == 1:
                dx, dy = r["det"][0][1] - r["bad"][0][0], r["det"][0][2] - r["bad"][0][1]
                if abs(dx) < 70 and 0 < dy < 160: off[r["det"][0][0]].append((dx, dy))
    allo = np.median(np.concatenate([np.array(v) for v in off.values()]), 0)
    exp = {k: np.median(v, 0) for k, v in off.items() if len(v) >= 8}
    for _ in range(3):                                   # assign, then re-learn the offsets from the assigned pairs
        off = defaultdict(list)
        for rows in M.values():
            for r in rows:
                assign(r, exp, allo)
                for i, j, _q in r["pair"]:
                    off[r["det"][i][0]].append((r["det"][i][1] - r["bad"][j][0], r["det"][i][2] - r["bad"][j][1]))
        exp = {k: np.median(v, 0) for k, v in off.items() if len(v) >= 8}
    for rows in M.values():
        for r in rows:
            assign(r, exp, allo)
    return M, exp, allo


def assign(r, exp, allo):
    c = []
    for i, d in enumerate(r["det"]):
        e = exp.get(d[0], allo)
        for j, b in enumerate(r["bad"]):
            q = np.hypot(d[1] - b[0] - e[0], d[2] - b[1] - e[1])
            if q <= TOL: c.append((q, i, j))
    r["pair"], ui, uj = [], set(), set()
    for q, i, j in sorted(c):
        if i not in ui and j not in uj: ui.add(i); uj.add(j); r["pair"].append((i, j, q))
