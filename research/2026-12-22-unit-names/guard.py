"""Keep-a-clear-read guard and background discount: choose on auto23, read on auto24. fixed / broken = share of all graded
detections turned wrong->right / right->wrong. usage: guard.py SCORES"""
import sys
from multiprocessing import get_context
from namer import *
G = {}


def setup(d):
    for run in ("23", "24"):
        names, M = load(d, run); n = next(iter(M.values()))["n"]; G[run] = (names, M, n, {m: population(names, n, [M[m]["deck"]]) for m in M})
    G["bg"] = background(G["23"][1])


def job(j):
    run, c = j; names, M, n, pop = G[run]; k = Counter(); per = Counter(); tot = Counter(); poss = [0, 0]
    for m, z in M.items():
        nr = Namer(n, pop=pop[m], bg=G["bg"], **c)
        for r, T in zip(z["rows"], z["T"]):
            for d, g, t in zip(r["e"], nr.step(r["host"], r["e"]), T):
                poss[0] += z["ok"][g]; poss[1] += 1
                if t < 0: continue
                o = names.index(d[0]); k["n"] += 1; k["ok"] += g == t; k["fix"] += o != t and g == t; k["brk"] += o == t and g != t; tot[t] += 1; per[t] += g == t
    return run, c, k["ok"] / k["n"], np.mean([per[t] / tot[t] for t in tot if tot[t] >= 15]), poss[0] / poss[1], k["fix"] / k["n"], k["brk"] / k["n"]


show = lambda x: "right %.3f  per-unit %.3f  possible %.3f  fixed %.3f  broken %.3f" % x[2:]
if __name__ == "__main__":
    C = [dict()] + [dict(keep=(a, b)) for a in (.4, .5, .6) for b in (2, 3, 5, 8)] + [dict(gamma=g) for g in (.25, .5, .75, 1)] + \
        [dict(gamma=g, keep=(a, b)) for g in (.25, .5, .75) for a in (.4, .5) for b in (2, 3, 5)] + [dict(gamma=g, alpha=a, keep=(.4, b)) for g in (0, .5) for a in (.75, 1.25) for b in (3, 5)]
    with get_context("spawn").Pool(6, setup, sys.argv[1:2]) as p:
        r = p.map(job, [("23", c) for c in C], chunksize=2); h = p.map(job, [("24", c) for c in C], chunksize=2)
    for x, y in zip(r, h): print(f"{str(x[1]):58s} a23 {show(x)}  || a24 {show(y)}" if x[1] in ([dict()] + [q[1] for q in sorted(r, key=lambda q: -q[2] - q[3])[:9]]) else "", end="\n" if x[1] in ([dict()] + [q[1] for q in sorted(r, key=lambda q: -q[2] - q[3])[:9]]) else "")
