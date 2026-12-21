"""Dump per-frame tower reads (HEAD reader) for a23 matches: OUT/<match>.jsonl rows {ms, hp}."""
import sys, json, bisect
from pathlib import Path
REPO = Path("/Users/sebastian/ClashAI"); sys.path.insert(0, str(REPO))
import numpy as np
from PIL import Image
from pipeline.live.perception import Perception, to_ref
from pipeline.live import perception as P
from pipeline.live.agent import XBOW30_BAB
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
frames = sorted((REPO / "data/live_frames/a23").glob("f_*.jpg")); fms = [int(f.stem[2:]) for f in frames]
matches, cur = [], None
for l in open(REPO / "data/live_logs/auto23.jsonl"):
    r = json.loads(l)
    if r.get("event") == "match_start": cur = {"t": []}
    elif r.get("event") == "match_end" and cur: matches.append(cur); cur = None
    elif cur is not None and "t_host" in r: cur["t"].append(r["t_host"])
perc = Perception(XBOW30_BAB, models=REPO / "models" / "buildabot")
for mi in [int(x) for x in sys.argv[2:]]:
    m = matches[mi - 1]
    lo, hi = bisect.bisect_left(fms, int(min(m["t"]) * 1000)), bisect.bisect_right(fms, int(max(m["t"]) * 1000 + 15000))
    perc.reset_towers()
    with open(out / f"{mi}.jsonl", "w") as fo:
        for f, ms in zip(frames[lo:hi], fms[lo:hi]):
            ref = to_ref(np.asarray(Image.open(f).convert("RGB")))
            text, conf, t = perc.read_timer(ref)
            if t is None or conf < P.TIMER_IN_BATTLE_CONF:
                continue
            fo.write(json.dumps({"ms": ms, "t": t, "hp": perc.read_towers(ref)}) + "\n")
    print(mi, hi - lo, flush=True)
