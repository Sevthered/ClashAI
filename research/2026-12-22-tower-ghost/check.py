"""The tower-ghost box on auto23 (not used to choose it) and end to end. usage: check.py READS_DIR [workers]
(1) auto23 live reads: enemies in the box, how many have a level badge where one is expected; (2) the shipped reader on
auto24/25 frames that had a ghost, and on frames with an enemy near an enemy princess tower but outside the box: what else
changed against the same reader without the filter."""
import json, pickle, random, sys
from bisect import bisect_left
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/2026-12-22-reader-calibration")]
import badges
from pipeline.live import perception as PC
P = None
box = lambda x, y: PC.GHOST_Y[0] <= y < PC.GHOST_Y[1] and min(abs(x - c) for c in PC.ENEMY_PRINCESS_X) < PC.GHOST_DX


def init():
    global P
    from pipeline.live.agent import XBOW30_BAB
    P = PC.Perception(XBOW30_BAB, threads=1)


def work(j):
    kind, tag, f, arg = j
    img = np.asarray(Image.open(f).convert("RGB"))
    if kind == "a23":
        x, y = 65.5 + 32.56 * arg[0], 155.7 + 26.23 * arg[1]        # a badge sits 25-130 px above the foot
        return kind, tag, any(abs(b[0] - x) < 45 and 20 < y - b[1] < 135 for b in badges.find(img))
    ref = PC.to_ref(img); row = lambda: sorted((d.bab, d.side, round(d.x * 18, 2), round(d.y * 32, 2)) for d in P.read_units(ref, arg))
    new, keep = row(), P._tower_ghost
    P._tower_ghost = lambda *a: False
    old = row(); P._tower_ghost = keep
    gone, added = [u for u in old if u not in new], [u for u in new if u not in old]
    return kind, tag, (sum(box(u[2], u[3]) for u in old), sum(box(u[2], u[3]) for u in new), [u for u in gone if not box(u[2], u[3])], added)


if __name__ == "__main__":
    random.seed(0); jobs, m, n = [], -1, Counter()
    fs = sorted((ROOT / "data/live_frames/a23").glob("f_*.jpg")); ts = [int(f.stem[2:]) / 1000 for f in fs]
    for l in open(ROOT / "data/live_logs/auto23.jsonl"):
        d = json.loads(l)
        if d.get("event") == "match_start": m += 1
        if "reads" not in d: continue
        n["reads"] += 1; k = min(bisect_left(ts, d["t_host"]), len(ts) - 1)
        for u in d["reads"]["units"]:
            i = 4 if u[2] < 9 else 5
            if u[1] == 1 and box(u[2], u[3]) and (d["tower_frac"][i] or 0) > 0 and abs(ts[k] - d["t_host"]) < 0.3:
                n["ghosts"] += 1; jobs.append(("a23", (m, u[0]), str(fs[k]), (u[2], u[3])))
    g, r = [], []
    for p in sorted(Path(sys.argv[1]).glob("*.pkl")):
        for q in pickle.loads(p.read_bytes()):
            f = str(ROOT / f"data/live_frames/{p.stem[:3]}/f_{int(round(q['host'] * 1000)):012d}.jpg"); xy = [(d.x * 18, d.y * 32) for d in q["reads"].units if d.side == 1]
            if any(box(*z) for z in xy): g.append(("ghost frames", p.stem, f, tuple(q["alive"])))
            elif any(min(abs(z[0] - c) for c in PC.ENEMY_PRINCESS_X) < 3 and z[1] < 9 for z in xy): r.append(("near-tower frames", p.stem, f, tuple(q["alive"])))
    a23 = jobs; jobs = random.sample(a23, min(400, len(a23))) + random.sample(g, 150) + random.sample(r, min(150, len(r)))
    with get_context("spawn").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 6, init) as p: res = p.map(work, jobs, chunksize=8)
    a = [x for x in res if x[0] == "a23"]
    print(f"auto23: {n['ghosts']} enemies in the box on {n['reads']} reads; checked {len(a)}, with a badge {sum(x[2] for x in a)}", Counter(x[1] for x in a if x[2]).most_common(8))
    print("  by match, name:", Counter(j[1] for j in a23).most_common(12))
    for k in ("ghost frames", "near-tower frames"):
        v = [x[2] for x in res if x[0] == k]
        print(f"{k}: {len(v)}; units in the box {sum(x[0] for x in v)} -> {sum(x[1] for x in v)}; other units lost {sum(len(x[2]) for x in v)}, added {sum(len(x[3]) for x in v)}", [y for x in v for y in x[2] + x[3]][:6])
