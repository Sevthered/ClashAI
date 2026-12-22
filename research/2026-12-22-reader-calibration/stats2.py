"""Persistence of misses, position error, names, and what the unmatched detections are."""
import json, re, sys
from collections import Counter
from datetime import datetime, timezone
import numpy as np
from match import ROOT, load
from pipeline.live.perception import game_data
M, exp, allo = load(sys.argv[1], sys.argv[2]); gd = game_data(); rng = np.random.default_rng(0)
boot = lambda per: [round(float(np.percentile([sum(x[0] for x in s) / max(sum(x[1] for x in s), 1) for s in ([per[k] for k in rng.integers(len(per), size=len(per))] for _ in range(2000))], q)), 3) for q in (2.5, 97.5)]
rate = lambda per: (round(sum(p[0] for p in per) / max(sum(p[1] for p in per), 1), 3), boot(per), sum(p[1] for p in per))
# 1 persistence: badge tracks between consecutive reads (<= 1.2 s, one badge within 60 px both ways)
mm, mh, rec, solo = [], [], [], []
for rows in M.values():
    a, b, c, e = [0, 0], [0, 0], [0, 0], [0, 0]
    for r in rows:
        hit = {j for _, j, _ in r["pair"]}; c[0] += len(hit); c[1] += len(r["bad"])
    for p, r in zip(rows, rows[1:]):
        if r["host"] - p["host"] > 1.2: continue
        hp, hr = {j for _, j, _ in p["pair"]}, {j for _, j, _ in r["pair"]}
        for j, x in enumerate(r["bad"]):
            near = [k for k, y in enumerate(p["bad"]) if np.hypot(x[0] - y[0], x[1] - y[1]) < 60]
            if len(near) != 1 or sum(np.hypot(p["bad"][near[0]][0] - z[0], p["bad"][near[0]][1] - z[1]) < 60 for z in r["bad"]) != 1: continue
            q = a if near[0] not in hp else b; q[0] += j not in hr; q[1] += 1
    mm.append(a); mh.append(b); rec.append(c)
print("recall", rate(rec)); print("P(miss | missed last read)", rate(mm)); print("P(miss | seen last read)  ", rate(mh))
# 2 position error, tiles (offset residual per name)
dx, dy = [], []
for rows in M.values():
    for r in rows:
        for i, j, _ in r["pair"]:
            d, b = r["det"][i], r["bad"][j]
            if d[0] in exp: dx.append((d[1] - b[0] - exp[d[0]][0]) / 32.56); dy.append((d[2] - b[1] - exp[d[0]][1]) / 26.23)
rob = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
print("position sd tiles: x %.2f (robust %.2f)  y %.2f (robust %.2f)  -- includes badge / animation jitter" % (np.std(dx), rob(dx), np.std(dy), rob(dy)))
# 3 names: against the official deck (auto24)
nm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower().replace("the log", "log").replace("the_log", "log"))
cards = {nm(c): v for c, v in gd["cards"].items()}; B = {}
for l in open(ROOT / "data/live_logs/battlelog.jsonl"):
    d = json.loads(l)
    if d.get("opponent"): B[datetime.strptime(d["battleTime"], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc).timestamp()] = [nm(c["name"]) for c in d["opponent"][0]["cards"]]
st = [json.loads(l)["time"] for l in open(ROOT / "data/live_logs/auto24.jsonl") if '"match_start"' in l]
ok, okj, wrong, cls = [], [], Counter(), []
for m, rows in M.items():
    units = None
    if m[:3] == "a24":
        t0 = st[int(m[5:])]; end = [t for t in B if t0 < t < t0 + 420]
        if end:
            deck = B[min(end)]; units = set().union(*[set(cards[c].get("units") or []) for c in deck if c in cards]); miss = [c for c in deck if c not in cards]
            if miss: print(m, "cards not in game data", miss)
    a, b, c = [0, 0], [0, 0], Counter()
    for r in rows:
        di = {i for i, _, _ in r["pair"]}
        for i, d in enumerate(r["det"]):
            tx, ty = (d[1] - 65.5) / 32.56, (d[2] - 155.7) / 26.23
            if units is not None:
                q = a if i in di else b; q[1] += 1; q[0] += d[0] in units
                if i in di and d[0] not in units: wrong[d[0]] += 1
            if i in di: c["matched"] += 1; continue
            k = ("enemy tower art" if ty < 7.5 and (abs(tx - 3.5) < 2 or abs(tx - 14.5) < 2 or (abs(tx - 9) < 2.6 and ty < 5))
                 else "at one of my units" if any(np.hypot((d[1] - z[1]) / 32.56, (d[2] - z[2]) / 26.23) < 1.5 for z in r["mine"])
                 else "beside a real enemy" if any(np.hypot((d[1] - z[0] - allo[0]) / 32.56, (d[2] - z[1] - 60) / 26.23) < 2.5 for z in r["bad"]) else "alone")
            c[k] += 1
    if units is not None: ok.append(a); okj.append(b)
    c["real"] = sum(len(r["bad"]) for r in rows); c["reads"] = len(rows); cls.append(c)
print("matched detections with a possible name", rate(ok)); print("unmatched detections with a possible name", rate(okj)); print("impossible names", wrong.most_common(12))
for k in ("enemy tower art", "at one of my units", "beside a real enemy", "alone"): print(f"{k:20s} per read", rate([(c[k], c["reads"]) for c in cls]), " per real enemy", rate([(c[k], c["real"]) for c in cls])[0])
print("training boards for reference: 2.4 enemies/read; live truth", rate([(c["real"], c["reads"]) for c in cls]))
