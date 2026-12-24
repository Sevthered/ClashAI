"""Tesla v lone bridge Hogs: the agent's Teslas as tapped / as landed, and ONE fixed tile for every Hog (no hindsight per attack).

    ROYALE_RUNTIME=unpinned-linux python tesla_hog.py attacks.json OUT.json"""
import json
import multiprocessing as mp
import statistics as st
import sys

import study as T


def prep(o):
    flip = o["x"] > 9
    m = lambda x: 18 - x if flip else x
    at = (min(max(int(m(o["x"])), 1), 16), 17)
    sp = [(T.BODY[n], min(max(m(x), .6), 17.4), min(max(y, .6), 31)) for n, x, y in o["own"] if n in T.BODY]
    return m, at, sp


def job(j):
    i, o, s, own = j
    m, at, sp = prep(o)
    dt = next((p["dt"] for p in o["plays"] if p["ok"]), .5)
    f = T.fight("HogRider", at, ["Tesla"], () if own == "bare" else sp); f.start(); full = f.hp()
    f.e.step([], max(0, round((dt + T.LAG_S) * 20) + s)); b = f.e.save_state(); out = {}
    for xy in T.tiles("Tesla"):
        f.e.load_state(b)
        r = f.e.step([f.Cmd(0, 0, T.c(xy[0]), T.c(xy[1]))], 0)[0]
        if r.status == 0: out[f"{xy[0]},{xy[1]}"] = f.lost(full)
    ag = None
    p = next((p for p in o["plays"] if p["ok"]), None)
    if p and p["card"] == "tesla":
        ag = []
        for dx in (0, -1):
            f.e.load_state(b); r = f.e.step([f.Cmd(0, 0, int(min(max(m(p["x"] + dx), .1), 17.9) * T.S), int(p["y"] * T.S))], 0)[0]
            ag.append((f.lost(full), round(r.x / T.S, 1), round(r.y / T.S, 1)))
    return i, s, own, out, ag


if __name__ == "__main__":
    A = [o for o in json.load(open(sys.argv[1])) if o["card"] == "HogRider" and not o["others"] and 16.4 <= o["y"] <= 18.7]
    with mp.Pool(12) as p: R = p.map(job, [(i, o, s, w) for i, o in enumerate(A) for s in (-6, 0, 6) for w in ("bare", "own")], chunksize=2)
    json.dump(dict(attacks=A, rows=R), open(sys.argv[2], "w"))
    print("agent's Teslas (first reply): run, match, t | tapped: damage, x, y | landed one tile left | live damage")
    for i, s, w, _, ag in R:
        if s == 0 and w == "own" and ag:
            o = A[i]; print("  ", o["run"], o["match"], round(o["t"]), "hog x", o["x"], "dt", next(p["dt"] for p in o["plays"] if p["ok"]), ag, None if None in o["lost"] else round(sum(max(0, v) for v in o["lost"][1:]) * 2534), "mixed" if o["mixed"] else "")
    for w in ("bare", "own"):
        rows = [r[3] for r in R if r[2] == w]; keys = set.intersection(*[set(r) for r in rows])
        sc = sorted((st.mean(r[k] for r in rows), sum(r[k] == 0 for r in rows) / len(rows), k) for k in keys)
        print(w, "fixed tile over", len(rows), "cases: best", [(round(a), f"{b:.0%} zero", k) for a, b, k in sc[:8]], "| median tile", round(sc[len(sc) // 2][0]))
        for part, sel in (("even attacks pick, odd score", 0),):
            tr = [r[3] for r in R if r[2] == w and r[0] % 2 == 0]; te = [r[3] for r in R if r[2] == w and r[0] % 2]
            k = min(keys, key=lambda k: st.mean(r[k] for r in tr)); print("   ", part, k, round(st.mean(r[k] for r in te)))
