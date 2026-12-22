"""Cap on the deck prior, chosen on auto23, read on auto24. first = right names on the first read of a track (a unit just
appeared), clear = right -> wrong share among detections whose own top score is >= 0.6. usage: cap.py SCORES"""
import sys
from multiprocessing import get_context
from namer import *
G = {}


def setup(d):
    for run in ("23", "24"):
        names, M = load(d, run); n = next(iter(M.values()))["n"]; G[run] = (names, M, n, {m: population(names, n, [M[m]["deck"]]) for m in M})
    G["bg"] = background(G["23"][1])


def job(j):
    run, c = j; names, M, n, pop = G[run]; k = Counter(); per = Counter(); tot = Counter()
    for m, z in M.items():
        nr = Namer(n, pop=pop[m], bg=G["bg"], gamma=.75, **c)
        for r, T in zip(z["rows"], z["T"]):
            got = nr.step(r["host"], r["e"])
            for d, g, t, x in zip(r["e"], got, T, nr.tr):
                if t < 0: continue
                o = names.index(d[0]); k["n"] += 1; k["ok"] += g == t; k["brk"] += o == t and g != t; tot[t] += 1; per[t] += g == t
                if x["seen"] == 1: k["n1"] += 1; k["ok1"] += g == t; k["old1"] += o == t
                if d[4] >= .6 and o == t: k["nc"] += 1; k["bc"] += g != t
    return run, c, k["ok"] / k["n"], np.mean([per[t] / tot[t] for t in tot if tot[t] >= 15]), k["brk"] / k["n"], k["ok1"] / k["n1"], k["old1"] / k["n1"], k["bc"] / k["nc"]


show = lambda x: "right %.3f per-unit %.3f broken %.3f first %.3f (now %.3f) clear broken %.3f" % x[2:]
if __name__ == "__main__":
    C = [dict()] + [dict(floor=f) for f in (1.5, 2, 2.5, 3, 3.5, 4)] + [dict(sat=q) for q in (.3, 1, 3)] + [dict(sat=q, floor=f) for q in (.3, 1) for f in (2, 2.5, 3, 3.5)] + [dict(floor=f, eps=e) for f in (2, 2.5, 3) for e in (.01,)]
    with get_context("spawn").Pool(6, setup, sys.argv[1:2]) as p:
        r = p.map(job, [(q, c) for q in ("23", "24") for c in C], chunksize=2)
    for x, y in zip(r[:len(C)], r[len(C):]): print(f"{str(x[1]):28s} a23 {show(x)} || a24 {show(y)}")
