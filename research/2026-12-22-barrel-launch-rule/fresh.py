"""Old vs shipped launch rule on auto27 matches 5-8 (recorded after the rule was fixed). usage: fresh.py OUT.png"""
import bisect, glob, json, sys
from multiprocessing import get_context
import numpy as np
from PIL import Image, ImageDraw
import dets as DT, rules as R
from pipeline.live.barrel import THR, PAIR_MIN_SCORE, BarrelWatch
if __name__ == "__main__":
    fr = sorted(glob.glob(str(DT.ROOT / "data/live_frames/a27/f_*.jpg"))); ts = np.array([int(f[-16:-4]) / 1000 for f in fr]); M, cur = [], None
    for r in map(json.loads, open(DT.ROOT / "data/live_logs/auto27.jsonl")):
        if r.get("event") == "match_start": cur = []; M.append(cur)
        elif "decision" in r and cur is not None:
            cur.append((r["t_host"], fr[int(np.argmin(abs(ts - r["t_host"])))], "goblin_barrel" in ((r.get("opp_cycle") or {}).get("deck") or []), r["reads"]["t_sec"], r["decision"].get("card") if r["decision"]["play"] else None, r["decision"].get("rule")))
    M = M[4:]; need = sorted({r[1] for m in M for r in m})
    with get_context("spawn").Pool(6, DT.init) as p: D = dict(p.imap_unordered(DT.work, need, chunksize=20))
    cells = []
    for k, m in enumerate(M, 5):
        ev = {}
        for name in ("old", "new", "all0.5"):
            w = BarrelWatch(launch_rule=name == "new")
            for t, f, seen, ts_, *_ in m:
                if name != "new": w.min_pair = THR if (seen or name == "all0.5") else PAIR_MIN_SCORE
                if w.update_dets(t, [(np.array([x, y]), s) for x, y, s in D[f]]) is not None:
                    w.answered(t); q = next((e for e in ev if abs(e - t) <= 3), t); ev.setdefault(q, [ts_, set()])[1].add(name)
        for t, (s, who) in sorted(ev.items()):
            im = Image.new("RGB", (4 * 130, 208))
            for j, dt in enumerate((-.6, 0, 1, 2.2)): im.paste(Image.open(fr[int(np.argmin(abs(ts - t - dt)))]).convert("RGB").crop((40, 60, 690, 1010)).resize((129, 188)), (j * 130, 20))
            ImageDraw.Draw(im).text((2, 3), f"{len(cells)}  m{k} t{s:.0f} {sorted(who)}", fill=(255, 255, 0)); cells.append(im); print(len(cells) - 1, "m", k, round(s), sorted(who))
    W = Image.new("RGB", (3 * 526, 212 * ((len(cells) + 2) // 3)))
    for i, im in enumerate(cells): W.paste(im, ((i % 3) * 526, (i // 3) * 212))
    W.save(sys.argv[1])
