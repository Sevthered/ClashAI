"""Confirmation rules on cached detections (dets.py). "seen" = the opponent's Goblin Barrel is in the tracked deck.
usage: rules.py DETS.pkl BATTLELOG.jsonl"""
import bisect, datetime as dt, json, pickle, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline.live.barrel import LAUNCH_Y_MAX, PAIR_MIN_SCORE, THR, BarrelWatch

LAUNCH_X = 120.0
def launched(bw, t, found, win):
    return any(p[1] <= LAUNCH_Y_MAX and abs(p[0] - 359) <= LAUNCH_X and t - t1 <= win for t1, p, _ in bw.dets)
RULES = {
    "now: 0.65, 0.5 once seen": lambda bw, t, f, seen: THR if seen else PAIR_MIN_SCORE,
    "launch only: 0.5 if launch, else 0.65": lambda bw, t, f, seen: THR if launched(bw, t, f, 1.6) else PAIR_MIN_SCORE,
    "always 0.5": lambda bw, t, f, seen: THR,
    "always 0.65": lambda bw, t, f, seen: PAIR_MIN_SCORE,
}


def run(rule, seq, dets, seen=lambda i: False):
    bw, out = BarrelWatch(), []
    for i, (t, f) in enumerate(seq):
        d = [(np.array([x, y]), s) for x, y, s in dets[f]]
        bw.min_pair = rule(bw, t, d, seen(i))
        if bw.update_dets(t, d) is not None:
            out.append(t); bw.answered(t)
    return out


if __name__ == "__main__":
    Z = pickle.load(open(sys.argv[1], "rb")); D = Z["dets"]
    log = [json.loads(l) for l in open(sys.argv[2])]
    tm = lambda b: dt.datetime.strptime(b["battleTime"], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=dt.timezone.utc).timestamp()
    B = sorted((tm(b), [c["name"] for c in b["opponent"][0]["cards"]]) for b in log)
    for m in Z["matches"]:
        k = bisect.bisect_left([b[0] for b in B], m["start"]); m["deck"] = B[k][1] if k < len(B) and B[k][0] - m["start"] < 420 else None
    gb = [m for m in Z["matches"] if m["deck"] and "Goblin Barrel" in m["deck"]]; no = [m for m in Z["matches"] if m["deck"] and "Goblin Barrel" not in m["deck"]]
    print(len(gb), "matches with Goblin Barrel,", len(no), "without,", len(Z["matches"]) - len(gb) - len(no), "no deck")
    for name, rule in RULES.items():
        hit = []
        for ph in (0, 1):
            for L in Z["flights"]:
                c = run(rule, L["frames"][ph::2], D); hit.append(any(L["land"] - 5 <= t <= L["land"] for t in c))
        mm = lambda M: [run(rule, [(r[0], r[1]) for r in m["rows"]], D, lambda i, m=m: "goblin_barrel" in m["rows"][i][2]) for m in M]
        a, b = mm(gb), mm(no)
        print(f"{name:42s} labelled flights {sum(hit)}/{len(hit)}   confirms: barrel decks {sum(map(len, a))} in {len(gb)}   other decks {sum(map(len, b))} in {len(no)} (all false)")
    pickle.dump((gb, no), open(Path(sys.argv[1]).with_name("gbno.pkl"), "wb"))
