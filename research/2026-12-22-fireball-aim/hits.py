"""(1) steadier velocities (over ~1 / ~1.5 s, any name) as predictors; (2) enemies inside the ring at impact for the
recorded Fireballs: aim as played vs re-aimed. usage: hits.py READS_DIR TRACKS.pkl"""
import pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import evaluate as E
D = pickle.load(open(sys.argv[2], "rb")); B = D["badges"]; OFF = np.array([9.5, 70.1])
R = {p.stem: pickle.loads(p.read_bytes()) for p in Path(sys.argv[1]).glob("*.pkl")}
by = defaultdict(list)
for f in B: by[Path(f).parent.name].append((int(Path(f).stem[2:]) / 1000, f))
for v in by.values(): v.sort()


def slow_v(rows, i, x, y, span):
    """Chain nearest enemy detections (any name) back over ``span`` s; least-squares velocity, None under 3 points."""
    pts, p, t = [(rows[i]["host"], x, y)], np.array([x, y]), rows[i]["host"]
    for k in range(i - 1, max(-1, i - 8), -1):
        h = rows[k]["host"]
        if rows[i]["host"] - h > span + .3: break
        c = [np.array([d.x * 18, d.y * 32]) for d in rows[k]["reads"].units if d.side == 1 and d.key is not None]
        if not c: continue
        q = min(c, key=lambda q: np.hypot(*(q - p)))
        if np.hypot(*(q - p)) <= .6 + 2.0 * (t - h): pts.append((h, *q)); p, t = q, h
    if len(pts) < 3: return None
    a = np.array(pts); u = a[:, 0] - a[:, 0].mean(); return np.array([(u * a[:, 1]).sum(), (u * a[:, 2]).sum()]) / (u ** 2).sum()


err, fb = defaultdict(list), []
for m, i, kind, t in D["win"]:
    rows, host = R[m], R[m][i]["host"]; fr = [q for q in by[m.split("_")[0]] if host - .02 <= q[0] <= host + 3.6]
    if not fr: continue
    en = E.velocities(rows, i); L = rows[i]["log"]["decision"]
    if kind == "any":
        b0, used = B[fr[0][1]], set()
        for n, x, y, v in en:
            c = [(np.hypot(E.PXX(x) - b[0] - OFF[0], E.PXY(y) - b[1] - OFF[1]), j) for j, b in enumerate(b0) if j not in used]
            if not c or min(c)[0] > 48 or not 12 <= y <= 27: continue
            j = min(c)[1]; used.add(j); T = E.impact(x, y); q = E.track(fr, B, b0[j][:2], fr[0][0], host + T)
            if q is None: continue
            q = np.array([x + (q[0] - b0[j][0]) / 32.56, y + (q[1] - b0[j][1]) / 26.23]); p = np.array([x, y])
            w1, w2 = slow_v(rows, i, x, y, 1.0), slow_v(rows, i, x, y, 1.5)
            if w2 is None: continue                                  # same units for every row of the table
            err["stay"].append(np.hypot(*(p - q))); err["live lead 1.3"].append(np.hypot(*(p + (0 if v is None else v * 1.3) - q)))
            for nm, w in (("1.0 s fit", w1 if w1 is not None else w2), ("1.5 s fit", w2)):
                for k in (.5, .75, 1): err[f"{nm} x {k} to impact"].append(np.hypot(*(p + w * T * k - q)))
    else:
        ax, ay = L["x"] * 18, L["y"] * 32
        if ay < 13: continue                                         # at their towers: not aimed at units
        T = E.impact(ax, ay); land = min(fr, key=lambda q: abs(q[0] - host - T + .12))
        bad = np.array([((b[0] + OFF[0] - 65.5) / 32.56, (b[1] + OFF[1] - 155.7) / 26.23) for b in B[land[1]]]).reshape(-1, 2)
        cnt = lambda a: int((np.hypot(bad[:, 0] - a[0], bad[:, 1] - a[1]) <= 3.0).sum())    # ring 2.5 + unit radius
        o = {"played": cnt((ax, ay))}
        for nm, f in (("live v to impact", lambda x, y, v: v), ("1.5 s fit to impact", lambda x, y, v: slow_v(rows, i, x, y, 1.5))):
            sh = []
            for n, x, y, v in en:
                led = np.array([x, y]) + (0 if v is None else v * 1.3); w = f(x, y, v)
                if np.hypot(*(led - [ax, ay])) <= 3.0: sh.append((np.array([x, y]) + (0 if w is None else w * T)) - led)
            o[nm] = cnt(np.array([ax, ay]) + (np.mean(sh, 0) if sh else 0))
        best = max((cnt((gx, gy)) for gx in np.arange(1.5, 17, 1) for gy in np.arange(14.5, 29, 1)), default=0)
        fb.append((m, round(rows[i]["reads"].t_sec or 0), o, best, len(bad)))
print("units with a 1.5 s history:", len(err["stay"]))
for k, e in err.items(): e = np.array(e); print(f"{k:28s} median {np.median(e):.2f}  within 1.5: {np.mean(e <= 1.5):.2f}  within 2.5: {np.mean(e <= 2.5):.2f}")
ks = list(fb[0][2]); print("\ndefensive Fireballs", len(fb))
for k in ks: v = np.array([f[2][k] for f in fb]); print(f"{k:22s} enemies in ring, mean {v.mean():.2f}; hit nothing {np.sum(v == 0)}")
print("best possible spot      mean %.2f; nothing on board %d" % (np.mean([f[3] for f in fb]), sum(f[3] == 0 for f in fb)))
for k in ks[1:]:
    d = np.array([f[2][k] - f[2]["played"] for f in fb]); print(k, "better", (d > 0).sum(), "worse", (d < 0).sum(), "hit->miss", sum(f[2]["played"] > 0 and f[2][k] == 0 for f in fb), "miss->hit", sum(f[2]["played"] == 0 and f[2][k] > 0 for f in fb))
for f in fb: print(f)
