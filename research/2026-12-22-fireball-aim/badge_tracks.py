"""Enemy level badges on every frame from 0.6 s before to 3.4 s after (a) each accepted Fireball and (b) 14 random reads
per match with an enemy past the river line, auto24-26. usage: badge_tracks.py READS_DIR OUT.pkl [workers]
OUT = {"win": [(match, row index, kind, t_host)], "badges": {frame path: badges}}"""
import pickle, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research" / "2026-12-22-reader-calibration")]


def work(f):
    import badges
    from PIL import Image
    return f, badges.find(np.asarray(Image.open(f).convert("RGB")))


if __name__ == "__main__":
    rng, win, need = np.random.default_rng(0), [], set()
    for p in sorted(Path(sys.argv[1]).glob("*.pkl")):
        rows = pickle.loads(p.read_bytes()); run = p.stem.split("_")[0]
        files = sorted((ROOT / f"data/live_frames/{run}").glob("f_*.jpg")); ts = np.array([int(f.stem[2:]) / 1000 for f in files])
        fb = [i for i, r in enumerate(rows) if r["log"].get("accepted") and r["log"]["decision"].get("card") == "fireball"]
        ok = [i for i, r in enumerate(rows) if i not in fb and any(d.side == 1 and 12 <= d.y * 32 <= 27 for d in r["reads"].units)]
        pick = sorted(rng.choice(ok, min(14, len(ok)), replace=False)) if ok else []
        for kind, idx in (("fb", fb), ("any", pick)):
            for i in idx:
                t = rows[i]["log"]["t_host"]; win.append((p.stem, int(i), kind, t))
                need |= {str(f) for f in np.array(files)[(ts > t - .6) & (ts < t + 3.4)]}
    print(len(win), "windows", len(need), "frames", flush=True)
    with get_context("spawn").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as pool:
        B = dict(pool.imap_unordered(work, sorted(need), chunksize=40))
    pickle.dump({"win": win, "badges": B}, open(sys.argv[2], "wb")); print("done")
