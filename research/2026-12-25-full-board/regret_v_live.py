"""Is the simulator right about WHICH card? Every real play: regret = simulated loss of our play - simulated loss of the best other choice. If the sim is right, more regret = more damage
taken live, at the same threat.   live = a + b * undefended + r * regret + (nuisance: tower HP left).   .venv/bin/python regret_v_live.py TAG [WINDOW_S]
Intervals by resampling matches. `clean`: no new enemy card in the window (the agent's detector)."""
import collections
import json
import random
import statistics as st
import sys

import numpy as np

sys.path.insert(0, "research/2026-12-22-full-review/scripts/live")
import lib  # noqa: E402

tag, H = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 10.0; D = json.load(open(f"data/board_cands_{tag}.json"))["moments"]; V = json.load(open(f"data/board_out_{tag}.json")); L = {}
rows = []
for o, v in zip(D, V):
    k = o["run"]
    if k not in L: L[k] = lib.load(k)
    R = [r for r in L[k][o["match"] - 1]["recs"] if r["reads"]["t_sec"] is not None]; i = next(j for j, r in enumerate(R) if r["reads"]["t_sec"] == o["t"]); q = R[i]["decision"]
    if [q.get("card")] != [o["model"][0]] or abs(q["x"] * 18 - o["model"][1]) > 1.1 or abs(32 - q["y"] * 32 - o["model"][2]) > 1.1: continue        # only where the model's choice IS what was played
    if any(None in a for a in (v[0], v[1])): continue
    t = R[i]["t_host"]; J = [j for j in range(i, len(R)) if R[j]["t_host"] - t <= H]
    if R[J[-1]]["t_host"] - t < H - 1: continue
    a, b = R[i]["tower_frac"], R[J[-1]]["tower_frac"]
    if None in a[1:3] or None in b[1:3]: continue
    live = sum(max(0, (x if x is not None else 1) - (y if y is not None else 1)) * h for x, y, h in zip(a[:3], b[:3], (4824, 2534, 2534)))
    m = lambda a: st.mean(x[0] for x in a); opts = [m(a) for a in v[2:] if None not in a]
    if not opts: continue
    clean = not any(p[0] > o["t"] + .2 for j in J for p in R[j].get("opp_plays", [])); alone = not any(R[j]["decision"]["play"] and R[j].get("accepted") for j in J[1:])
    rows.append(dict(live=live, und=m(v[0]), mod=m(v[1]), best=min(opts), n=len(o["names"]), clean=clean, alone=alone, g=(k, o["match"]), hp=sum(o["hp"][1:]), card=o["model"][0], el=o["elixir"] or 5))


def fit(R, cols):
    A = np.array([[1] + [c(r) for c in cols] for r in R], float); y = np.array([r["live"] for r in R], float); M = collections.defaultdict(list); [M[r["g"]].append(i) for i, r in enumerate(R)]; ks = list(M); rng = random.Random(0)
    f = lambda k: np.linalg.lstsq(A[k], y[k], rcond=None)[0]; b = f(np.arange(len(R))); B = np.array([f(np.array([i for m in rng.choices(ks, k=len(ks)) for i in M[m]])) for _ in range(1500)])
    return [(b[j + 1], *np.percentile(B[:, j + 1], [2.5, 97.5])) for j in range(len(cols))]


show = lambda t: "%.2f [%.2f, %.2f]" % t
print(len(rows), "real plays with a full window of", H, "s")
for name, f in (("all", lambda r: True), ("one enemy card", lambda r: r["n"] == 1), ("two or more", lambda r: r["n"] >= 2), ("two or more, clean", lambda r: r["n"] >= 2 and r["clean"]), ("all clean", lambda r: r["clean"])):
    R = [r for r in rows if f(r)]; reg = lambda r: max(0, r["mod"] - r["best"]); w = fit(R, [lambda r: r["best"], reg, lambda r: r["hp"] / 1000, lambda r: r["el"]])
    hi, lo = [r for r in R if reg(r) > 300], [r for r in R if reg(r) <= 50 and r["und"] > 200]
    print(f"{name:20s} n {len(R):4d}: unavoidable loss {show(w[0])} | REGRET {show(w[1])} | poor choice by the sim (> 300): n {len(hi)}, live {st.mean(r['live'] for r in hi):.0f} (sim best {st.mean(r['best'] for r in hi):.0f}, ours {st.mean(r['mod'] for r in hi):.0f});"
          f" good choice: n {len(lo)}, live {st.mean(r['live'] for r in lo):.0f} (sim {st.mean(r['mod'] for r in lo):.0f}, undefended {st.mean(r['und'] for r in lo):.0f} v {st.mean(r['und'] for r in hi):.0f})")

print("\nThe same with the size of the threat (undefended loss) held fixed as well, and matched groups:")
for name, f in (("all", lambda r: True), ("two or more", lambda r: r["n"] >= 2), ("two or more, clean", lambda r: r["n"] >= 2 and r["clean"]), ("auto23-26", lambda r: r["g"][0] <= "auto26"), ("auto27-30", lambda r: r["g"][0] > "auto26"),
                ("no second play of ours in the window", lambda r: r["alone"])):
    R = [r for r in rows if f(r)]; reg = lambda r: max(0, r["mod"] - r["best"]); w = fit(R, [lambda r: r["best"], reg, lambda r: r["und"], lambda r: r["hp"] / 1000, lambda r: r["el"]])
    out = []
    for lo, hi in ((300, 900), (900, 1600), (1600, 4000)):                  # the same threat, poor against good choice
        B = [r for r in R if lo < r["und"] <= hi]; p, g = [r["live"] for r in B if reg(r) > 300], [r["live"] for r in B if reg(r) <= 100]
        if len(p) >= 8 and len(g) >= 8: out.append(f"{lo}-{hi}: poor {st.mean(p):.0f} (n {len(p)}) v good {st.mean(g):.0f} (n {len(g)})")
    print(f"{name:38s} n {len(R):4d}: REGRET {show(w[1])} | threat {show(w[2])} | undefended " + "; ".join(out))
