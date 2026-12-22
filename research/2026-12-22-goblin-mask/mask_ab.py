"""Enemy goblins near my princess towers after live barrel answers: tower-tile mask on vs off on the same frames.
usage: mask_ab.py OUT.json [workers]"""
import json, sys, time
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


def work(ev):
    import numpy as np
    from PIL import Image
    from pipeline.live.perception import to_ref
    run, th, tower, card, files, deck = ev
    out = []
    for f, dt in files:
        ref = to_ref(np.asarray(Image.open(f).convert("RGB")))
        row = lambda ds: [[d.bab, round(d.x * 18, 2), round(d.y * 32, 2), round(d.score, 2)] for d in ds
                          if d.side == 1 and d.y * 32 > 20 and d.bab.endswith("goblin")]
        out.append(dict(dt=round(dt, 2), f=Path(f).name, on=row(P.read_units(ref)),
                        off=row(P.read_units(ref, (True, False, False, True, True, True)))))
    return dict(run=run, t=th, tower=tower, card=card, deck=deck, frames=out)


if __name__ == "__main__":
    evs = []
    for run in (23, 24, 25):
        fs = sorted((ROOT / f"data/live_frames/a{run}").glob("f_*.jpg")); ts = [int(f.stem[2:]) / 1000 for f in fs]
        for l in open(ROOT / f"data/live_logs/auto{run}.jsonl"):
            d = json.loads(l)
            if "decision" in d and d["decision"].get("rule") == "barrel" and d.get("accepted"):
                a, b = bisect_left(ts, d["t_host"] + 0.5), bisect_left(ts, d["t_host"] + 6.5)
                evs.append((run, d["t_host"], d["decision"]["barrel"], d["decision"]["card"],
                            [(str(fs[k]), ts[k] - d["t_host"]) for k in range(a, b, 2)], d["opp_cycle"]["deck"]))
    t0 = time.time()
    with get_context("spawn").Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 3, init) as p:
        res = p.map(work, evs, chunksize=1)
    Path(sys.argv[1]).write_text(json.dumps(res))
    print(len(res), "events", sum(len(r["frames"]) for r in res), "frames", f"{time.time() - t0:.0f}s")
    for r in res:
        n_on = sum(bool(f["on"]) for f in r["frames"]); n_off = sum(bool(f["off"]) for f in r["frames"])
        gb = "goblin_barrel" in r["deck"]
        print(r["run"], r["t"], r["tower"], r["card"], "GB seen" if gb else "-", f"frames {len(r['frames'])} on {n_on} off {n_off}",
              "max on/off", max([len(f["on"]) for f in r["frames"]] + [0]), max([len(f["off"]) for f in r["frames"]] + [0]))
