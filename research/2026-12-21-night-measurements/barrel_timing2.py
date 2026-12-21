import json, glob, sys, bisect, statistics as st
import numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/Users/sebastian/ClashAI")
from pipeline.live.barrel import BarrelWatch
old, new = [], []
for fn in sorted(glob.glob("data/flight_labels/auto*_det.json")):
    run = fn.split("auto")[1].split("_")[0]
    fr = sorted(Path(f"data/live_frames/a{run}").glob("f_*.jpg")); ms = [int(f.stem[2:]) for f in fr]
    for e in json.load(open(fn)):
        if not any(b["kind"] == "barrel" for b in e["boxes"]): continue
        L = e["landing"]["t_host"]
        for phase in (0, 1):
            bw = BarrelWatch(); conf = cast = None
            lo, hi = bisect.bisect_left(ms, L * 1000 - 6000), bisect.bisect_right(ms, L * 1000 + 500)
            for j in range(lo + phase, hi, 2):
                t = ms[j] / 1000
                th = bw.update(t, np.asarray(Image.open(fr[j]).convert("RGB")))
                if th and conf is None: conf = t
                if th and t >= th.cast_at: cast = t; break
            if conf is not None: old.append(conf - L)
            if cast is not None: new.append(cast - L)
def q(v):
    v = sorted(v); return f"n {len(v)} median {st.median(v):+.2f} p10 {v[len(v)//10]:+.2f} p90 {v[9*len(v)//10]:+.2f}"
print("cast - first goblin read, old (at confirmation):", q(old))
print("cast - first goblin read, new (launch + 0.4 s): ", q(new))
print("target ~ -2.69 (launch + 0.4 with launch = read - 3.09); later is safer than earlier")
