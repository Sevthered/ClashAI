"""Raw Perception reads of the frame nearest each logged live decision, one pickle per match (policy-independent, so
every policy arm replays the same reads). usage: cache_reads.py OUT_DIR [workers]"""
import json, pickle, sys, time
from bisect import bisect_left
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
P = None


def init():
    global P
    from pipeline.live.agent import XBOW30_BAB
    from pipeline.live.perception import Perception
    P = Perception(XBOW30_BAB, threads=1)


def matches(run):
    segs, cur = [], None
    for l in open(ROOT / f"data/live_logs/auto{run}.jsonl"):
        d = json.loads(l)
        if d.get("event") == "match_start":
            cur = []; segs.append(cur)
        elif "t_host" in d and cur is not None:
            cur.append(d)
    return [(run, i, s) for i, s in enumerate(segs) if len(s) > 100]


def work(job):
    import numpy as np
    from PIL import Image
    from pipeline.live.agent import MY_KING_FULL, TowerTracker
    (run, i, recs), out = job
    t0 = time.time()
    files = sorted((ROOT / f"data/live_frames/a{run}").glob("f_*.jpg"))
    ts = [int(f.stem[2:]) / 1000 for f in files]
    P.reset_towers()
    towers, standing, rows, far = TowerTracker(my_king_max=MY_KING_FULL), (True,) * 6, [], 0
    for rec in recs:
        k = bisect_left(ts, rec["t_host"])
        k = min((j for j in (k - 1, k) if 0 <= j < len(ts)), key=lambda j: abs(ts[j] - rec["t_host"]))
        if abs(ts[k] - rec["t_host"]) > 0.4:
            far += 1
            continue
        r = P.read(np.asarray(Image.open(files[k]).convert("RGB")), standing=standing)
        if not r.in_battle:
            continue
        frac, alive = towers.update(r.tower_hp, ts[k])
        standing = tuple(alive)
        rows.append(dict(host=ts[k], reads=r, frac=list(frac), alive=list(alive), log=rec))
    f = Path(out) / f"a{run}_m{i}.pkl"
    f.with_suffix(".tmp").write_bytes(pickle.dumps(rows))
    f.with_suffix(".tmp").rename(f)
    return f"{f.name} {len(rows)}/{len(recs)} rows, no near frame {far}, {time.time() - t0:.0f}s"


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    jobs = sorted(matches(24) + matches(25), key=lambda m: -len(m[2]))
    with get_context("spawn").Pool(n, init) as pool:
        for m in pool.imap_unordered(work, [(j, str(out)) for j in jobs]):
            print(m, flush=True)
