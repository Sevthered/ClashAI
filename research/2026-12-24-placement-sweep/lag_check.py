"""Which landing delay makes the sim agree with the live tower damage? One free number (the delay from decision to landing, counted from the
enemy's first sight), with and without the known Tesla offset (one tile left before auto28, wiki 2026-12-23).

    ROYALE_RUNTIME=unpinned-linux python lag_check.py attacks.json OUT.json"""
import json
import multiprocessing as mp
import sys

import study as T


def job(j):
    i, o, lag, shift = j
    T.LAG_S = lag
    if shift and o["run"] < "auto28":
        o = dict(o, plays=[dict(p, x=p["x"] - 1) if p["card"] == "tesla" else p for p in o["plays"]])
    r = T.real_job((i, o, ("fixed", None)))[2]
    return i, lag, shift, (r["actual"][1] if r["actual"] else r["none"]), r["none"]


if __name__ == "__main__":
    A = [o for o in json.load(open(sys.argv[1])) if o["card"] != "GoblinBarrel" and not o["others"] and 16.4 <= o["y"] <= 18.7
         and not o["mixed"] and None not in o["lost"] and o["span"] >= 9 and any(p["ok"] for p in o["plays"])]
    live = [round((max(0, o["lost"][1]) + max(0, o["lost"][2])) * 2534 + max(0, o["lost"][0]) * 4824) for o in A]
    lags = [.6, .9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.4]
    with mp.Pool(10) as p: R = p.map(job, [(i, o, l, s) for i, o in enumerate(A) for l in lags for s in (0, 1)], chunksize=4)
    json.dump(dict(attacks=A, live=live, rows=R), open(sys.argv[2], "w"))
    rk = lambda v: [sorted(v).index(a) + (v.count(a) - 1) / 2 for a in v]
    import statistics as st
    hog = [i for i, o in enumerate(A) if o["card"] == "HogRider"]
    for s in (0, 1):
        for l in lags:
            d = {i: v for i, a, b, v, _ in R if a == l and b == s}
            f = lambda I: f"n {len(I)} sim {st.mean(d[i] for i in I):4.0f} live {st.mean(live[i] for i in I):4.0f} spearman {st.correlation(rk([d[i] for i in I]), rk([live[i] for i in I])):5.2f} abs err {st.mean(abs(d[i] - live[i]) for i in I):4.0f} within 1 hit {sum(abs(d[i] - live[i]) <= 330 for i in I)}"
            print("tesla shift" if s else "as tapped  ", l, "| all", f(list(range(len(A)))), "| hog", f(hog))
