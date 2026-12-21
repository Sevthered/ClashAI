import json, glob, sys, bisect
import numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/Users/sebastian/ClashAI")
from pipeline.live.barrel import BarrelWatch
def replay(run, t_lo, t_hi, phase):
    fr = sorted(Path(f"data/live_frames/a{run}").glob("f_*.jpg")); ms = [int(f.stem[2:]) for f in fr]
    bw = BarrelWatch()
    for j in range(bisect.bisect_left(ms, t_lo * 1000) + phase, bisect.bisect_right(ms, t_hi * 1000), 2):
        t = ms[j] / 1000
        n0 = len(bw.dets)
        th = bw.update(t, np.asarray(Image.open(fr[j]).convert("RGB")))
        if th:
            return round(t, 2), [round(float(d[2]), 2) for d in bw.dets[-2:]], [int(d[1][1]) for d in bw.dets[-2:]]
    return None
true = []
for fn in sorted(glob.glob("data/flight_labels/auto*_det.json")):
    run = fn.split("auto")[1].split("_")[0]
    for e in json.load(open(fn)):
        if not any(b["kind"] == "barrel" for b in e["boxes"]): continue
        L = e["landing"]["t_host"]
        r = replay(run, L - 6, L + 0.5, 0)
        if r: true.append(min(r[1]))
ev = json.load(open("/private/tmp/claude-502/s/237954705513/scratchpad/blog/events.json"))
false_ = []
for k, (run, t0, tw, ts) in enumerate(ev):
    for ph in (0, 1):
        r = replay(run, t0 - 4, t0 + 0.6, ph)
        if r:
            print("live event", k, "phase", ph, "min pair score", min(r[1]), "ys", r[2], "REAL" if k in (3, 9) else "false?")
            if k not in (3, 9): false_.append(min(r[1]))
            break
import statistics as st
t = sorted(true); f = sorted(false_)
print("true flights: n", len(t), "min-pair-score p10 %.2f p25 %.2f median %.2f" % (t[len(t)//10], t[len(t)//4], st.median(t)))
print("false alarms:", f)
for thr in (0.55, 0.6, 0.65, 0.7):
    print(f"thr {thr}: keeps {sum(x>=thr for x in t)}/{len(t)} true, {sum(x>=thr for x in f)}/{len(f)} false")
