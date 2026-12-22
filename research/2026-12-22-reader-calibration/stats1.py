import sys; from collections import Counter; import numpy as np
from match import load
M, exp, allo = load(sys.argv[1], sys.argv[2]); print("offsets known for", len(exp), "names; default", allo)
per = []; crowd = {k: [0, 0] for k in ("1", "2-3", "4-6", "7+")}; junk = Counter(); nr = 0; res = []
for m, rows in M.items():
    nb = nd = np_ = 0
    for r in rows:
        nr += 1; hit = {j for _, j, _ in r["pair"]}; di = {i for i, _, _ in r["pair"]}
        nb += len(r["bad"]); nd += len(r["det"]); np_ += len(r["pair"]); res += [q for *_, q in r["pair"]]
        for j, b in enumerate(r["bad"]):
            n = sum(np.hypot(b[0] - c[0], b[1] - c[1]) < 85 for c in r["bad"]); k = "1" if n == 1 else "2-3" if n < 4 else "4-6" if n < 7 else "7+"
            crowd[k][0] += j in hit; crowd[k][1] += 1
        junk.update(d[0] for i, d in enumerate(r["det"]) if i not in di)
    per.append((m, len(rows), nb / len(rows), nd / len(rows), np_ / max(nb, 1), (nd - np_) / len(rows), 1 - np_ / max(nd, 1)))
print("match reads badges/read dets/read recall unmatched/read unmatched share")
for p in per: print("%s %d  %.2f  %.2f  %.2f  %.2f  %.2f" % p)
a = np.array([p[2:] for p in per]); print("mean over matches", a.mean(0).round(3), "sd", a.std(0).round(3))
print("recall by badges within ~2.6 tiles:", {k: (round(h / max(n, 1), 3), n) for k, (h, n) in crowd.items()})
print("assignment distance px p50/p90", np.percentile(res, [50, 90]).round(1)); print("unmatched detections by name:", junk.most_common(25))
