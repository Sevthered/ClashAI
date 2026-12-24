"""Where does our tower damage come from: lone attacks, or several enemies? Every loss of tower HP in the live logs, by the enemy bodies seen on our side in the 3 s before."""
import collections
import statistics as st
import sys

sys.path.insert(0, "research/2026-12-22-full-review/scripts/live")
import lib  # noqa: E402

HP = {0: 4824, 1: 2534, 2: 2534}; RUNS = ["auto23", "auto24", "auto25", "auto26", "auto27", "auto28", "auto29", "auto30"]
by_names, by_bodies, tot, nm, names = collections.Counter(), collections.Counter(), 0, 0, collections.Counter()
starts = 0; clean = collections.Counter()
for run in RUNS:
    for m in lib.load(run):
        R = [r for r in m["recs"] if r["reads"]["t_sec"] is not None]
        if len(R) < 100: continue
        nm += 1; T = [r["t_host"] for r in R]
        side = [[u for u in r["reads"]["units"] if u[1] == 1 and 32 - u[3] <= 18.7 and u[4] >= .45] for r in R]
        for i in range(1, len(R)):
            a, b = R[i - 1]["tower_frac"], R[i]["tower_frac"]
            d = sum((a[k] - b[k]) * HP[k] for k in (0, 1, 2) if None not in (a[k], b[k]) and a[k] - b[k] >= .01)
            for u in side[i]: names[u[0]] += 1
            if d <= 0: continue
            w = [j for j in range(max(0, i - 6), i + 1)]; ns = set(u[0] for j in w for u in side[j]); nb = max((len(side[j]) for j in w), default=0)
            tot += d; by_names["0" if not ns else "1" if len(ns) == 1 else "2" if len(ns) == 2 else "3+"] += d; by_bodies["0" if nb == 0 else "1" if nb == 1 else "2-3" if nb <= 3 else "4+"] += d
        last = -99
        for i, r in enumerate(R):                                # non-overlapping windows with an attack on our side
            if len(side[i]) < 1 or T[i] - last < 6: continue
            plays = [p[0] for j in range(i, len(R)) if T[j] - T[i] <= 7.5 for p in R[j].get("opp_plays", []) if p[0] > r["reads"]["t_sec"] + .2]
            last = T[i]; starts += 1; k = "1 body" if len(side[i]) == 1 else "2-3" if len(side[i]) <= 3 else "4+"
            clean[(k, "no new enemy card in 7.5 s" if not plays else "new card")] += 1
print(nm, "matches; tower damage a match", round(tot / nm)); print("by different enemy cards on our side in the 3 s before:", {k: f"{v / tot:.0%}" for k, v in sorted(by_names.items())})
print("by bodies:", {k: f"{v / tot:.0%}" for k, v in sorted(by_bodies.items())}); print("windows:", starts, dict(clean)); print("enemy bodies on our side (reads):", names.most_common(70))
