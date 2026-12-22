"""Every enemy detection of the shipped reader on the frame nearest each logged decision, with the detector's score for
EVERY unit name there (enemy channel: at the cell, and the max over its 3x3 cells). One pickle per match.
usage: cache_scores.py OUT_DIR RUN[:FIRST-LAST] [workers]"""
import json, pickle, sys, time
from bisect import bisect_left
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline.live import perception as PC
P = None


def init():
    global P
    from pipeline.live.agent import XBOW30_BAB
    P = PC.Perception(XBOW30_BAB, threads=1)


def work(j):
    key, f, alive = j
    ref = PC.to_ref(np.asarray(Image.open(f).convert("RGB"))); sess = P.units_m; inp = sess.get_inputs()
    out = sess.run(None, {inp[0].name: np.ascontiguousarray(PC.crop(ref, PC.UNIT_VIEW_BOX)[None])})
    P.units_m = type("C", (), {"get_inputs": lambda s: inp, "run": lambda s, *a: [o.copy() for o in out]})()
    ds = P.read_units(ref, alive); P.units_m = sess
    e = out[0][0][1::2]; rows = []
    for d in ds:
        if d.side != 1:
            rows.append((d.bab, 0, d.x * 18, d.y * 32, d.score, None, None)); continue
        ys, xs = np.nonzero(e[P.units.index(d.bab)] == np.float32(d.score)); y, x = int(ys[0]), int(xs[0])
        rows.append((d.bab, 1, d.x * 18, d.y * 32, d.score, e[:, y, x].astype(np.float16),
                     e[:, max(0, y - 1):y + 2, max(0, x - 1):x + 2].max((1, 2)).astype(np.float16)))
    return key, rows


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); run, _, rng = sys.argv[2].partition(":")
    lo, hi = (int(v) for v in rng.split("-")) if rng else (0, 999); t0 = time.time()
    fs = sorted((ROOT / f"data/live_frames/a{run}").glob("f_*.jpg")); ts = [int(f.stem[2:]) / 1000 for f in fs]; m, S = -1, {}
    for l in open(ROOT / f"data/live_logs/auto{run}.jsonl"):
        d = json.loads(l)
        if d.get("event") == "match_start": m += 1
        elif "reads" in d and lo <= m <= hi:
            k = min((q for q in (bisect_left(ts, d["t_host"]) - 1, bisect_left(ts, d["t_host"])) if 0 <= q < len(ts)), key=lambda q: abs(ts[q] - d["t_host"]))
            if abs(ts[k] - d["t_host"]) < 0.4:
                S.setdefault(m, []).append((ts[k], str(fs[k]), tuple(f is None or f > 0 for f in d["tower_frac"]), d))
    with get_context("spawn").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 6, init) as p:
        for m, rows in S.items():
            if len(rows) < 100: continue
            r = dict(p.imap_unordered(work, [(i, f, a) for i, (_, f, a, _) in enumerate(rows)], chunksize=8))
            D = [dict(host=h, t=d["reads"]["t_sec"], det=r[i], play=(d["decision"] if d.get("accepted") else None)) for i, (h, _, _, d) in enumerate(rows)]
            (out / f"a{run}_m{m}.pkl").write_bytes(pickle.dumps(D)); print(f"a{run}_m{m} {len(D)} {time.time() - t0:.0f}s", flush=True)
