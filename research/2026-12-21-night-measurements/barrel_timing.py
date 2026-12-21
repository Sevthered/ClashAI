"""Replay BarrelWatch at the live 2 Hz read rate over every labelled live barrel flight: when does it confirm,
relative to the landing (first goblin read), and with which detections."""
import json, glob, sys, bisect
import numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/Users/sebastian/ClashAI")
from pipeline.live.barrel import BarrelWatch
out = []
for fn in sorted(glob.glob("data/flight_labels/auto*_det.json")):
    run = fn.split("auto")[1].split("_")[0]
    fdir = Path(f"data/live_frames/a{run}")
    fr = sorted(fdir.glob("f_*.jpg")); ms = [int(f.stem[2:]) for f in fr]
    for k, e in enumerate(json.load(open(fn))):
        if not any(b["kind"] == "barrel" for b in e["boxes"]):
            continue
        L = e["landing"]["t_host"] * 1000
        side = "L" if e["landing"]["x"] < 9 else "R"
        bw = BarrelWatch(); res = None
        for phase in (0, 1):
            bw = BarrelWatch(); res = None
            lo, hi = bisect.bisect_left(ms, L - 6000), bisect.bisect_right(ms, L + 500)
            for j in range(lo + phase, hi, 2):
                th = bw.update(ms[j] / 1000, np.asarray(Image.open(fr[j]).convert("RGB")))
                if th:
                    res = (round((ms[j] - L) / 1000, 2), th.tower, [(round(float(d[1][1])), round(float(d[2]), 2)) for d in bw.dets][-3:])
                    break
            out.append((run, k, phase, side, res))
            print(run, k, phase, side, res, flush=True)
json.dump(out, open("/private/tmp/claude-502/s/237954705513/scratchpad/barrel_timing.json", "w"))
