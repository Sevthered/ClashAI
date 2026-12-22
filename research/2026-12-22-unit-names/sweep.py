"""Train the confusion correction on one run, score namers on another. usage: sweep.py SCORES TRAIN TEST [workers]"""
import sys, time
from multiprocessing import get_context
from namer import *
G = {}


def setup(d, a, b):
    import torch; torch.set_num_threads(1)
    names, tr = load(d, a); _, te = load(d, b); n = next(iter(te.values()))["n"]
    G.update(names=names, te=te, n=n, pop={m: population(names, n, [te[m]["deck"]]) for m in te}, W=dict(None_=None))
    G["fit"] = lambda l2: G["W"].setdefault(l2, fit(tr, l2))


def job(j):
    k, c = j; c = dict(c)
    if c.pop("live", 0): return k, evaluate(G["te"], lambda m: None, G["names"])
    l2, pop = c.pop("l2", None), c.pop("pop", 0); W = G["fit"](l2) if l2 else None
    return k, evaluate(G["te"], lambda m: Namer(G["n"], W=W, pop=G["pop"][m] if pop else None, **c), G["names"])


V = {"live now": dict(live=1), "track": dict(alpha=0), "deck+pop": dict(pop=1), "learned, no track, no deck": dict(l2=1e-3, alpha=0, track=False)}
for l2 in (3e-4, 1e-3, 3e-3): V[f"learned l2 {l2} + track"] = dict(l2=l2, alpha=0); V[f"learned l2 {l2} + track + deck+pop"] = dict(l2=l2, pop=1)
for a, b in ((0.5, .02), (1.5, .02), (1, .005), (1, .08), (2, .02)): V[f"learned 1e-3 + track + deck+pop a{a} b{b}"] = dict(l2=1e-3, pop=1, alpha=a, base=b)
if __name__ == "__main__":
    t = time.time()
    with get_context("spawn").Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 5, setup, sys.argv[1:4]) as p: res = dict(p.imap_unordered(job, V.items()))
    for k in V: print(f"{k:46s}", line(res[k]))
    b = max((k for k in V if k != "live now"), key=lambda k: sum(c[0] for c, _ in res[k].values())); print("best:", b, worst(res[b]))
    print("per match:", " ".join(f"{m.split('_')[1]} {res['live now'][m][0][0] / res['live now'][m][0][1]:.2f}>{res[b][m][0][0] / res[b][m][0][1]:.2f}" for m in res[b]), f"{time.time() - t:.0f}s")
