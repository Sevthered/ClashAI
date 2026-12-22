"""End-to-end read_units on the same network outputs: old 0.4 / 0.2 near my towers / 0.2 and goblins exempt from my
princess-tile mask. Frames: real barrels +1.5..2.7 s (goblins), +5.5 s on (control), goblin-free matches (hard frames).
usage: variants.py mask_ab.json [workers]"""
import json, random, sys
from bisect import bisect_left
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.live import perception as PC
P = None


def init():
    global P
    from pipeline.live.agent import XBOW30_BAB
    P = PC.Perception(XBOW30_BAB, threads=1)


def work(job):
    kind, f = job
    ref = PC.to_ref(np.asarray(Image.open(f).convert("RGB")))
    sess, blocked = P.units_m, P._blocked
    inp = sess.get_inputs()
    out = sess.run(None, {inp[0].name: np.ascontiguousarray(PC.crop(ref, PC.UNIT_VIEW_BOX)[None])})
    P.units_m = type("C", (), {"get_inputs": lambda s: inp, "run": lambda s, *a: [o.copy() for o in out]})()
    g = 2 * P.units.index("goblin") + 1

    def exempt(st):
        m = blocked(st)
        for x0, y0, x1, y1 in PC.TOWER_TILES[1:3]: m[g, PC.ROWS - 1 - y1:PC.ROWS - y0, x0:x1 + 1] = False
        return m
    r = []
    for conf, bl in ((0.4, blocked), (0.2, blocked), (0.2, exempt)):
        PC.GOBLIN_NEAR_CONF, P._blocked = conf, bl
        ds = P.read_units(ref)
        r.append((sum(d.bab == "goblin" and d.side == 1 and min(np.hypot(d.x * 18 - x, d.y * 32 - y) for x, y in PC.MY_PRINCESS_XY) <= 3.5 for d in ds),
                  sorted((d.bab, d.side) for d in ds if d.bab != "goblin")))
    P.units_m, P._blocked = sess, blocked
    return kind, [x[0] for x in r], [x[1] != r[0][1] for x in r]


def jobs(path):
    out = []
    for r in json.load(open(path)):
        if "goblin_barrel" in r["deck"]:
            for f in r["frames"]:
                k = "goblins" if 1.5 <= f["dt"] <= 2.7 else "control" if f["dt"] >= 5.5 else None
                if k: out.append((k, str(ROOT / f"data/live_frames/a{r['run']}/{f['f']}")))
    pool = []
    for run in (23, 24, 25):
        fs = sorted((ROOT / f"data/live_frames/a{run}").glob("f_*.jpg")); ts = [int(f.stem[2:]) / 1000 for f in fs]
        segs = []
        for l in open(ROOT / f"data/live_logs/auto{run}.jsonl"):
            d = json.loads(l)
            if d.get("event") == "match_start": segs.append([])
            elif "t_host" in d and segs: segs[-1].append(d)
        for s in segs:
            c = s[-1]["opp_cycle"] if len(s) >= 100 else None
            if not c or not c["complete"] or any("goblin" in x for x in c["deck"]): continue
            for d in s:
                if any(u[1] == 1 and u[3] > 18 for u in d["reads"]["units"]):
                    k = min(bisect_left(ts, d["t_host"]), len(ts) - 1)
                    if abs(ts[k] - d["t_host"]) < 0.4: pool.append(("goblin-free", str(fs[k])))
    random.seed(0)
    return out + random.sample(pool, 300)


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4, init) as p:
        res = p.map(work, jobs(sys.argv[1]), chunksize=4)
    print("frames with >=1 goblin at a tower | mean goblins | frames where OTHER units changed;  old 0.4 / 0.2 / 0.2+exempt")
    for k in ("goblins", "control", "goblin-free"):
        a = np.array([r[1] for r in res if r[0] == k]); o = np.array([r[2] for r in res if r[0] == k])
        print(f"{k:12s} n={len(a)}", (a > 0).mean(0).round(3), a.mean(0).round(2), o.sum(0))
