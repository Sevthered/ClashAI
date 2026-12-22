"""Settings of the training-free namer: one-at-a-time and a small grid on auto23, then the pick on auto24. usage: tune.py SCORES"""
import itertools, sys
from multiprocessing import get_context
from namer import *
G = {}
B = dict(alpha=1.0, base=.02, eps=.02, decay=.8, use=6, prior_n=3.0, near=True)


def setup(d):
    for run in ("23", "24"):
        names, M = load(d, run); n = next(iter(M.values()))["n"]; G[run] = (names, M, n, {m: population(names, n, [M[m]["deck"]]) for m in M})


def job(j):
    run, c = j; names, M, n, pop = G[run]; c = dict(c); up = c.pop("pop", 1)
    r = evaluate(M, lambda m: Namer(n, pop=pop[m] if up else None, **c), names); a = sum(x for x, _ in r.values()); return run, j[1], a[0] / a[1], line(r)


if __name__ == "__main__":
    one = [dict(B, **{k: v}) for k, vs in dict(alpha=(.5, 1.5, 2, 3), base=(.005, .05, .1), eps=(.005, .01, .05), decay=(.6, .9, 1.0), use=(3, 12), prior_n=(1.5, 6, 12), near=(False,), pop=(0,)).items() for v in vs]
    grid = [dict(B, alpha=a, base=b, eps=e, decay=d, prior_n=p) for a, b, e, d, p in itertools.product((1, 1.5, 2), (.02, .05), (.01, .02, .05), (.8, .9, 1.0), (3, 6))]
    with get_context("spawn").Pool(6, setup, sys.argv[1:2]) as p:
        r = p.map(job, [("23", c) for c in [B] + one + grid], chunksize=4)
        for x in r[:1 + len(one)]: print({k: v for k, v in x[1].items() if B.get(k) != v} or "base", x[3])
        top = sorted(r, key=lambda x: -x[2])[:5]; print("top on auto23:"); [print(" ", x[1], x[3]) for x in top]
        print("auto24, base:", job.__name__ and p.map(job, [("24", B)])[0][3]); print("auto24, picked on auto23:", p.map(job, [("24", top[0][1])])[0][3])
