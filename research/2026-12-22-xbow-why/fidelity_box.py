"""Box: per X-Bow 3.0 replay, real vs engine crowns and tower HP. usage: fidelity_box.py OUT.json"""
import glob, gzip, json, sys
from multiprocessing import Pool
import numpy as np


def work(f):
    r = json.loads(gzip.open(f).read()); e, s = r.get("expected") or {}, r.get("resim") or {}
    return r["tag"], dict(real=e.get("crowns_by_side"), sim=s.get("crowns_by_side"), real_hp=e.get("tower_hp_by_side"), sim_hp=s.get("tower_hp_by_side"), end=s.get("end_tick") or s.get("tick"))


if __name__ == "__main__":
    tags = np.load("data/gen/xbow30_ft_ws80.npz")["tags"]; F = {}
    for d in ("all", "parent"):
        for f in glob.glob(f"scratchpad/gauntlet/ext/corpus_il/{d}/*.json.gz"): F[f.split("replay_")[-1][:-8]] = f
    fs = [F[k] for t in tags for k in (str(t), str(t).replace("replay_", "").replace("-", "")) if k in F]
    fs = list(dict.fromkeys(fs)); print(len(tags), "tags", len(fs), "files", str(tags[0]), next(iter(F)), flush=True)
    with Pool(6) as p: json.dump(dict(p.imap_unordered(work, fs, chunksize=20)), open(sys.argv[1], "w"))
    print("done")
