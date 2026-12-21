"""Tower reader A/B on a23: run read_towers + TowerTracker over each match's frames; per-frame cost, enemy-King reads,
final tracked HP. Run with the repo root (old worktree or HEAD) first on sys.path: python tower_ab.py ROOT OUT M..."""
import sys, json, time, bisect
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2]); sys.path.insert(0, str(root))
import numpy as np
from PIL import Image
from pipeline.live.perception import Perception, to_ref
from pipeline.live.agent import TowerTracker, XBOW30_BAB
REPO = Path("/Users/sebastian/ClashAI")
frames = sorted((REPO / "data/live_frames/a23").glob("f_*.jpg")); fms = [int(f.stem[2:]) for f in frames]
# match ranges from the log: decision rows' t_host between match_start / match_end
matches, cur = [], None
for l in open(REPO / "data/live_logs/auto23.jsonl"):
    r = json.loads(l)
    if r.get("event") == "match_start": cur = {"start": r["time"], "t": []}
    elif r.get("event") == "match_end" and cur: cur["end"] = r["time"]; matches.append(cur); cur = None
    elif cur is not None and "t_host" in r: cur["t"].append(r["t_host"])
want = [int(x) for x in sys.argv[3:]]
perc = Perception(XBOW30_BAB, models=REPO / "models" / "buildabot")
res = []
for mi in want:
    m = matches[mi - 1]
    lo, hi = bisect.bisect_left(fms, int(min(m["t"]) * 1000)), bisect.bisect_right(fms, int(max(m["t"]) * 1000))
    perc.reset_towers(); tr = TowerTracker(); cost = []; king = []; nread = [0] * 6
    for f, ms in zip(frames[lo:hi], fms[lo:hi]):
        ref = to_ref(np.asarray(Image.open(f).convert("RGB")))
        t0 = time.perf_counter(); hp = perc.read_towers(ref); cost.append(time.perf_counter() - t0)
        frac, alive = tr.update(hp, ms / 1000.0)
        for i, v in enumerate(hp): nread[i] += v is not None
        if hp[3] is not None: king.append(hp[3])
    cur_ = [None if v is None else round(v) for v in tr.cur]
    res.append({"match": mi, "start": m["start"], "n_frames": hi - lo, "ms_mean": round(1000 * float(np.mean(cost)), 1),
                "ms_p95": round(1000 * float(np.percentile(cost, 95)), 1), "reads": nread,
                "king_reads": len(king), "king_vals": sorted(set(king))[:6] + (["..."] if len(set(king)) > 6 else []),
                "king_lt1000": sum(v < 1000 for v in king), "final_cur": cur_,
                "alive": [bool(x) for x in alive], "max": [None if v is None else round(v) for v in tr.max]})
    print(json.dumps(res[-1]), flush=True)
out.write_text(json.dumps(res, indent=1))
