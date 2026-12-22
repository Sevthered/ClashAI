"""Enemy badges (score >= 0.55) for every cached read of auto24/25. usage: run_badges.py READS_DIR OUT.pkl [workers]"""
import pickle, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
import badges


def work(j):
    m, i, h = j
    f = ROOT / f"data/live_frames/{m[:3]}/f_{int(round(h * 1000)):012d}.jpg"
    return (m, i), badges.find(np.asarray(Image.open(f).convert("RGB")), 0.55)


if __name__ == "__main__":
    t = time.time()
    jobs = [(p.stem, i, r["host"]) for p in sorted(Path(sys.argv[1]).glob("*.pkl")) for i, r in enumerate(pickle.loads(p.read_bytes()))]
    with get_context("spawn").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 7) as p:
        res = dict(p.imap_unordered(work, jobs, chunksize=32))
    Path(sys.argv[2]).write_bytes(pickle.dumps(res)); print(len(res), "reads", f"{time.time() - t:.0f}s")
