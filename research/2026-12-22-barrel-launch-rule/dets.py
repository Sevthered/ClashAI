"""barrel_v4 peaks (>= THR) on (a) the frame nearest every live decision of auto24-27 and (b) every 2nd frame round each
labelled flight (both phases). usage: dets.py OUT.pkl [workers]"""
import bisect, glob, json, pickle, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
W = None


def init():
    global W
    import torch
    from pipeline.live.barrel import BarrelWatch
    torch.set_num_threads(1); W = BarrelWatch()


def work(f):
    from PIL import Image
    return f, [(float(x), float(y), float(s)) for x, y, s in W._detect(np.asarray(Image.open(f).convert("RGB")))]


if __name__ == "__main__":
    M, L, need = [], [], set()
    for run in (24, 25, 26, 27):
        fr = sorted(glob.glob(str(ROOT / f"data/live_frames/a{run}/f_*.jpg"))); ts = [int(f[-16:-4]) / 1000 for f in fr]
        cur = None
        for l in open(ROOT / f"data/live_logs/auto{run}.jsonl"):
            r = json.loads(l)
            if r.get("event") == "match_start": cur = dict(run=run, start=r["time"], rows=[], done=False); M.append(cur)
            elif r.get("event") == "match_end" and cur: cur["done"] = True
            elif "decision" in r and cur is not None:
                k = bisect.bisect_left(ts, r["t_host"]); k = min((j for j in (k - 1, k) if 0 <= j < len(ts)), key=lambda j: abs(ts[j] - r["t_host"]))
                d = r["decision"]
                cur["rows"].append((r["t_host"], fr[k], (r.get("opp_cycle") or {}).get("deck") or [], d.get("rule") if d["play"] else None, d.get("card") if d["play"] else None))
                need.add(fr[k])
    for fn in sorted(glob.glob(str(ROOT / "data/flight_labels/auto*_det.json"))):
        run = fn.split("auto")[-1].split("_")[0]
        fr = sorted(glob.glob(str(ROOT / f"data/live_frames/a{run}/f_*.jpg"))); ms = [int(f[-16:-4]) for f in fr]
        for e in json.load(open(fn)):
            if not any(b["kind"] == "barrel" for b in e["boxes"]): continue
            t = e["landing"]["t_host"]
            w = [(ms[j] / 1000, fr[j]) for j in range(bisect.bisect_left(ms, (t - 6) * 1000), bisect.bisect_right(ms, (t + .5) * 1000))]
            L.append(dict(run=run, land=t, frames=w)); need |= {f for _, f in w}
    M = [m for m in M if m["done"] and len(m["rows"]) > 20]
    print(len(M), "matches", len(L), "labelled flights", len(need), "frames", flush=True)
    with get_context("spawn").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 3, init) as p:
        D = dict(p.imap_unordered(work, sorted(need), chunksize=30))
    pickle.dump(dict(matches=M, flights=L, dets=D), open(sys.argv[1], "wb")); print("done")
