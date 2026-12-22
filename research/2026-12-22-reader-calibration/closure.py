"""Noise specs applied to the recorded TRUE enemy boards (badges), scored exactly like the live reader on the same
boards, after the agent's one-read hold. usage: [RUN=a24|a25] closure.py READS BADGES [SPEC ...]"""
import os
import sys
from collections import Counter
from types import SimpleNamespace
import numpy as np
from match import PX, assign, load
from names import possible
from pipeline import vocab
from pipeline.live import agent as A
from pipeline.live.perception import Detection, Perception
from pipeline.live_noise import CALIBRATED, apply_live_noise, parse_live_noise
from pipeline.obs_contract import BoardState, Unit, _fold_evo
OLD = "side=enemy,recall=0.75,coast=1,junk=0.2,junk_mode=near_enemy,pos=0.45,team=0.03,hp"
A9 = "recall=0.6,junk=0.35,pos=0.45,team=0.15,hp"
XY = lambda x, y: ((x - 65.5) / 32.56 / 18, (y - 155.7) / 26.23 / 32)
M, exp, allo = load(sys.argv[1], sys.argv[2]); key_of = Perception(A.XBOW30_BAB, threads=1).key_of; U = possible()
M = {m: r for m, r in M.items() if m.startswith(os.environ.get("RUN", "a"))}
cid = lambda bab: int(_fold_evo(key_of[bab]))
tower = lambda x, y: (y - 155.7) / 26.23 < 7.5 and min(abs((x - 65.5) / 32.56 - c) for c in (3.5, 9, 14.5)) < 2.6


def truth(m, rows):
    """Per read: [(class, badge)] -- class by majority of the names read along each badge track (possible ones first)."""
    tid, names, n = [], [], 0
    for q, r in enumerate(rows):
        cur, pr = [], {j: r["det"][i][0] for i, j, _ in r["pair"]}
        old = rows[q - 1]["bad"] if q and r["host"] - rows[q - 1]["host"] <= 1.2 else []
        used = set()
        for j, b in enumerate(r["bad"]):
            c = sorted((np.hypot(b[0] - o[0], b[1] - o[1]), k) for k, o in enumerate(old) if k not in used)
            if c and c[0][0] < 60: used.add(c[0][1]); t = tid[-1][c[0][1]]
            else: t = n; n += 1; names.append(Counter())
            if j in pr: names[t][pr[j]] += 1 if m not in U or pr[j] in U[m] else 0.01
            cur.append(t)
        tid.append(cur)
    lab = [cid(c.most_common(1)[0][0]) if c else cid("skeleton") for c in names]
    return [[(lab[t], b) for t, b in zip(ts, r["bad"])] for ts, r in zip(tid, rows)]


def live_units(rows):
    """The policy's enemies: reads, then LivePolicy.coast. Tower-art fakes left out (a reader bug, not in the specs)."""
    pol = SimpleNamespace(tracks=[]); out = []
    for r in rows:
        ds = [Detection("k", 1, *XY(d[1], d[2]), d[3], d[0]) for i, d in enumerate(r["det"])
              if any(i == p[0] for p in r["pair"]) or not tower(d[1], d[2])]
        q = SimpleNamespace(t_sec=r["t"], units=ds); A.LivePolicy.coast(pol, q)
        out.append([(cid(d.bab), *PX(d.x, d.y), 1.0, d.held) for d in q.units])
    return out


def sim_units(spec, rows, tr, rng):
    n, out = parse_live_noise(spec), []
    for r, bs in zip(rows, tr):
        us = tuple(Unit(c, 1, *np.clip(XY(b[0] + allo[0], b[1] + allo[1]), 0, 1), 1.0, None, None, 1.0) for c, b in bs)
        v = apply_live_noise(BoardState("sim", max(r["t"], 0.0), "tick", False, False, 5.0, True, 4.0, (), 0, (), us, (), ()), rng, n)
        out.append([(u.cls, *PX(u.x, u.y), 1.0, False) for u in v.units if u.side == 1])
    return out


def score(views, rows, tr, off):
    c = Counter()
    for q, (v, r, bs) in enumerate(zip(views, rows, tr)):
        x = dict(det=v, bad=[b for _, b in bs]); assign(x, off, allo)
        hit = {j: v[i][0] for i, j, _ in x["pair"]}
        c["reads"] += 1; c["real"] += len(bs); c["units"] += len(v); c["hit"] += len(hit); c["extra"] += len(v) - len(hit)
        c["right"] += sum(hit[j] == bs[j][0] for j in hit)
        if q and r["host"] - rows[q - 1]["host"] <= 1.2:
            for j, b in enumerate(x["bad"]):
                near = [k for k, o in enumerate(pb) if np.hypot(b[0] - o[0], b[1] - o[1]) < 60]
                if len(near) == 1 and sum(np.hypot(pb[near[0]][0] - z[0], pb[near[0]][1] - z[1]) < 60 for z in x["bad"]) == 1:
                    a = near[0] in ph; c["m" if not a else "h"] += 1; c["mm" if not a else "hm"] += j not in hit
                    if a and j in hit: c["two"] += 1; c["same"] += ph[near[0]] == hit[j]
        ph, pb = hit, x["bad"]
    return c


T = {m: truth(m, rows) for m, rows in M.items()}; off = {cid(k): v for k, v in exp.items()}; res = {}
res["LIVE"] = [score(live_units(rows), rows, T[m], off) for m, rows in M.items()]
for nm, sp in [("A9 (first arm)", A9), ("realistic 12-21", OLD), ("CALIBRATED", CALIBRATED)] + [(s, s) for s in sys.argv[3:]]:
    rng = np.random.default_rng(0)
    res[nm] = [score(sim_units(sp, rows, T[m], rng), rows, T[m], {}) for m, rows in M.items()]
print("after the hold        enemies seen  extra/real  right name|seen  P(miss|miss)  P(miss|hit)  same name twice  units/read")
f = lambda c: [c["hit"] / c["real"], c["extra"] / c["real"], c["right"] / c["hit"], c["mm"] / max(c["m"], 1), c["hm"] / max(c["h"], 1), c["same"] / max(c["two"], 1), c["units"] / c["reads"]]
rng = np.random.default_rng(1)
for k, v in res.items(): print(f"{k:18s}", "  ".join(f"{x:10.3f}" for x in f(sum(v, Counter()))))
b = np.array([f(sum((res["LIVE"][i] for i in rng.integers(len(M), size=len(M))), Counter())) for _ in range(500)])
print("LIVE 95% (matches)", "  ".join("%.3f-%.3f" % tuple(np.percentile(b[:, j], [2.5, 97.5])) for j in range(7)))
