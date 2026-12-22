"""Where are enemies when a Fireball lands? Predictors against tracked level badges, then old vs corrected aim on every
recorded Fireball. usage: evaluate.py READS_DIR TRACKS.pkl"""
import pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline.live import agent as A
from pipeline.live.perception import game_data

PXX, PXY = lambda x: 65.5 + 32.56 * x, lambda y: 155.7 + 26.23 * y           # tiles -> px (reader-calibration/match.py)
KING, T0, T1, RADIUS = np.array([9.0, 29.0]), 1.82, 0.061, 2.5
GD = game_data()["units"]
SPEED = {u: (v.get("speed") or 0) / 60 for u, v in GD.items()}
impact = lambda x, y: T0 + T1 * float(np.hypot(x - KING[0], y - KING[1]))


def velocities(rows, i):
    """Enemies of read i as the live lead sees them: [(name, x, y, vx, vy or None)] in tiles (own_fix not applied)."""
    prev, t = [], None
    for k in range(max(0, i - 4), i + 1):
        t, out = rows[k]["host"], []
        prev = [p for p in prev if 0 < t - p[0] <= A.GAP_S]
        for d in rows[k]["reads"].units:
            if d.side != 1 or d.key is None: continue
            x, y = d.x * 18, d.y * 32
            c = [p for p in prev if p[1] == d.bab and np.hypot(x - p[2], y - p[3]) <= A.VEL_MATCH_R]
            v = None
            if c:
                p = min(c, key=lambda p: np.hypot(x - p[2], y - p[3])); v = np.array([x - p[2], y - p[3]]) / (t - p[0])
                s = np.hypot(*v); v = v * min(1, A.MAX_SPEED / max(s, 1e-6))
            out.append((d.bab, x, y, v))
        kept = [p for p in prev if not any(p[1] == n and np.hypot(x - p[2], y - p[3]) <= A.VEL_MATCH_R + 1.5 for n, x, y, _ in out)]
        prev = [(t, n, x, y) for n, x, y, _ in out] + kept
    return out


def track(frames, B, start, t0, t_end):
    """Follow one badge (px) frame to frame; its px at t_end, or None if it is lost > 0.55 s before then."""
    p, last, v = np.array(start, float), t0, np.zeros(2)
    for t, f in frames:
        if t <= t0 or t > t_end + .05: continue
        g = p + v * (t - last); c = [np.array(b[:2]) for b in B[f]]
        if c:
            q = min(c, key=lambda q: np.hypot(*(q - g)))
            if np.hypot(*(q - g)) <= 16 + 45 * (t - last):
                v = .5 * v + .5 * (q - p) / (t - last); p, last = q, t
    return p + v * max(0, t_end - last) if t_end - last <= .55 else None


def predictors(n, x, y, v, T):
    c = SPEED.get(n, 0); o = {"stay": (x, y)}
    o["lead 1.3 (live)"] = (x + v[0] * 1.3, y + v[1] * 1.3) if v is not None else (x, y)
    o["measured v to impact"] = (x + v[0] * T, y + v[1] * T) if v is not None else (x, y)
    s = np.hypot(*v) if v is not None else 0
    if v is not None and s > .3 and c: w = v / s * min(s, 1.15 * c) if s > c else v
    elif v is None and c: w = np.array([0, c])
    else: w = v if v is not None else np.zeros(2)
    o["capped by card speed; new units walk down"] = (x + w[0] * T, y + w[1] * T)
    return o


def shrink(n, x, y, v, T, k):
    return (x + v[0] * T * k, y + v[1] * T * k) if v is not None else (x, y)


if __name__ == "__main__":
    D = pickle.load(open(sys.argv[2], "rb")); B = D["badges"]
    byrun = defaultdict(list)
    for f in B: byrun[Path(f).parent.name].append((int(Path(f).stem[2:]) / 1000, f))
    for v in byrun.values(): v.sort()
    R = {p.stem: pickle.loads(p.read_bytes()) for p in Path(sys.argv[1]).glob("*.pkl")}
    near = lambda fr, t: min(fr, key=lambda q: abs(q[0] - t))
    off = []
    for m, i, kind, t in D["win"]:                                  # badge -> foot offset
        E = velocities(R[m], i); b = B[near(byrun[m.split("_")[0]], R[m][i]["host"])[1]]
        if len(E) == len(b) == 1:
            o = (PXX(E[0][1]) - b[0][0], PXY(E[0][2]) - b[0][1])
            if abs(o[0]) < 70 and 0 < o[1] < 160: off.append(o)
    off = np.median(off, 0); print("badge->foot offset px", off.round(1), "from windows", len(D["win"]))
    err, runs, fb = defaultdict(list), [], []
    for m, i, kind, t in D["win"]:
        run = m.split("_")[0]; rows = R[m]; host = rows[i]["host"]; E = velocities(rows, i)
        fr = [q for q in byrun[run] if host - .02 <= q[0] <= host + 3.6]
        if not fr: continue
        b0, used, L = B[fr[0][1]], set(), rows[i]["log"]["decision"]
        ax, ay = (L["x"] * 18, L["y"] * 32) if kind == "fb" else (None, None)
        tr = []
        for n, x, y, v in E:
            c = [(np.hypot(PXX(x) - b[0] - off[0], PXY(y) - b[1] - off[1]), j) for j, b in enumerate(b0) if j not in used]
            if not c or min(c)[0] > 48: continue
            j = min(c)[1]; used.add(j); T = impact(ax, ay) if kind == "fb" else impact(x, y)
            q = track(fr, B, b0[j][:2], fr[0][0], host + T)
            tr.append((n, x, y, v, T, None if q is None else (x + (q[0] - b0[j][0]) / 32.56, y + (q[1] - b0[j][1]) / 26.23)))
        if kind == "any":
            for n, x, y, v, T, q in tr:
                if q is None or not 12 <= y <= 27: continue
                for k, p in predictors(n, x, y, v, T).items(): err[k].append(np.hypot(p[0] - q[0], p[1] - q[1]))
                for k in (.4, .5, .6, .7, .8): err[f"measured v x {k}"].append(np.hypot(*(np.array(shrink(n, x, y, v, T, k)) - q)))
                runs.append((m, v is None))
        else:
            # every badge on the board at impact, whether the reader saw the unit or not
            land = near(fr, host + impact(ax, ay) - .12)
            bad = np.array([((b[0] + off[0] - 65.5) / 32.56, (b[1] + off[1] - 155.7) / 26.23) for b in B[land[1]]]).reshape(-1, 2)
            fb.append((m, round(rows[i]["reads"].t_sec or 0), ax, ay, E, bad, L.get("rule")))
    print("\nenemies tracked to impact:", len(runs), "from", len({r[0] for r in runs}), "matches; no measured velocity:", sum(r[1] for r in runs))
    print(f"{'predictor':45s} median err  within 1.5  within 2.5 tiles")
    for k, e in err.items(): e = np.array(e); print(f"{k:45s} {np.median(e):8.2f} {np.mean(e <= 1.5):11.2f} {np.mean(e <= RADIUS):11.2f}")
    pickle.dump(fb, open(Path(sys.argv[2]).with_name("fb.pkl"), "wb"))
