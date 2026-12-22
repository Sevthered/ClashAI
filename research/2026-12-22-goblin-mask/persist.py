"""The shipped reader on every hard read (enemy unit in my half) of goblin-free matches: false goblins at my towers,
and how many last 2+ consecutive reads (what the opponent tracker needs to count a card). usage: persist.py [workers]"""
import json, sys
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
    key, f = job
    ds = P.read_units(PC.to_ref(np.asarray(Image.open(f).convert("RGB"))))
    return key, [(round(d.x * 18, 1), round(d.y * 32, 1), round(d.score, 2)) for d in ds if d.bab == "goblin" and d.side == 1
                 and min(np.hypot(d.x * 18 - x, d.y * 32 - y) for x, y in PC.MY_PRINCESS_XY) <= 3.5]


if __name__ == "__main__":
    jobs = []
    for run in (23, 24, 25):
        fs = sorted((ROOT / f"data/live_frames/a{run}").glob("f_*.jpg")); ts = [int(f.stem[2:]) / 1000 for f in fs]
        segs = []
        for l in open(ROOT / f"data/live_logs/auto{run}.jsonl"):
            d = json.loads(l)
            if d.get("event") == "match_start": segs.append([])
            elif "t_host" in d and segs: segs[-1].append(d)
        for mi, s in enumerate(segs):
            c = s[-1]["opp_cycle"] if len(s) >= 100 else None
            if not c or not c["complete"] or any("goblin" in x for x in c["deck"]): continue
            for i, d in enumerate(s):
                if any(u[1] == 1 and u[3] > 18 for u in d["reads"]["units"]):
                    k = min(bisect_left(ts, d["t_host"]), len(ts) - 1)
                    if abs(ts[k] - d["t_host"]) < 0.4: jobs.append(((run, mi, i), str(fs[k])))
    with get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 5, init) as p:
        hit = {k: v for k, v in p.imap_unordered(work, jobs, chunksize=16) if v}
    print(f"{len({k[:2] for k, _ in jobs})} matches, {len(jobs)} reads, false-goblin reads {len(hit)} ({len(hit) / len(jobs):.3f}),"
          f" with one on the previous read too: {sum((r, m, i - 1) in hit for r, m, i in hit)}")
    for k in sorted(hit): print(k, hit[k])
