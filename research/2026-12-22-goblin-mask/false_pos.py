"""Enemy-goblin peaks near my princess towers in matches whose COMPLETE opponent deck has no goblin-making card:
how often a lower threshold would invent goblins. usage: false_pos.py [n_frames]"""
import json, random, sys
from bisect import bisect_left
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.live.agent import XBOW30_BAB
from pipeline.live.perception import ROWS, UNIT_VIEW_BOX, Perception, crop, to_ref
pool, nm = [], 0
for run in (23, 24, 25):
    fs = sorted((ROOT / f"data/live_frames/a{run}").glob("f_*.jpg")); ts = [int(f.stem[2:]) / 1000 for f in fs]
    segs = []
    for l in open(ROOT / f"data/live_logs/auto{run}.jsonl"):
        d = json.loads(l)
        if d.get("event") == "match_start": segs.append([])
        elif "t_host" in d and segs: segs[-1].append(d)
    for s in segs:
        if len(s) < 100 or not s[-1]["opp_cycle"]["complete"] or any("goblin" in c for c in s[-1]["opp_cycle"]["deck"]):
            continue
        nm += 1
        for d in s:                                   # only reads with some enemy unit in my half: the hard frames
            if any(u[1] == 1 and u[3] > 18 for u in d["reads"]["units"]):
                k = min(bisect_left(ts, d["t_host"]), len(ts) - 1)
                if abs(ts[k] - d["t_host"]) < 0.4: pool.append(fs[k])
random.seed(0); n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
S = random.sample(pool, min(n, len(pool)))
P = Perception(XBOW30_BAB, threads=1); g = P.units.index("goblin"); v = []
for f in S:
    ref = to_ref(np.asarray(Image.open(f).convert("RGB")))
    pr = P.units_m.run(None, {P.units_m.get_inputs()[0].name: np.ascontiguousarray(crop(ref, UNIT_VIEW_BOX)[None])})[0][0][2 * g + 1]
    sub = pr.shape[0] // ROWS; yy, xx = np.indices(pr.shape)
    near = np.minimum(np.hypot((xx + .5) / sub - 3.5, (yy + .5) / sub - 25.5), np.hypot((xx + .5) / sub - 14.5, (yy + .5) / sub - 25.5)) <= 3
    v.append(float(pr[near].max()))
v = np.array(v)
print(f"{nm} goblin-free matches, pool {len(pool)}, sampled {len(v)}:", "  ".join(f">={t}: {(v >= t).sum()} ({(v >= t).mean():.3f})" for t in (.1, .15, .2, .3, .4)))
