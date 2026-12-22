"""Do wrong (impossible) names stick between reads? auto24, single badge tracks. usage: names.py READS BADGES"""
import json, re, sys
from collections import Counter
from datetime import datetime, timezone
import numpy as np
from match import ROOT, load
from pipeline.live.perception import game_data
nm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower().replace("the log", "log").replace("the_log", "log"))


def possible():
    """auto24 match -> the unit names its real deck can put on the board."""
    cards = {nm(c): v for c, v in game_data()["cards"].items()}; B = {}
    for l in open(ROOT / "data/live_logs/battlelog.jsonl"):
        d = json.loads(l)
        if d.get("opponent"): B[datetime.strptime(d["battleTime"], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc).timestamp()] = [nm(c["name"]) for c in d["opponent"][0]["cards"]]
    st = [json.loads(l)["time"] for l in open(ROOT / "data/live_logs/auto24.jsonl") if '"match_start"' in l]
    return {f"a24_m{i}": set().union(*[set(cards[c].get("units") or []) for c in B[min(t for t in B if t0 < t < t0 + 420)]])
            for i, t0 in enumerate(st) if any(t0 < t < t0 + 420 for t in B)}


def pairs(rows):
    """(name or None at t-1, name or None at t) of each unambiguous badge track step."""
    for p, r in zip(rows, rows[1:]):
        if r["host"] - p["host"] > 1.2: continue
        a, b = {j: p["det"][i][0] for i, j, _ in p["pair"]}, {j: r["det"][i][0] for i, j, _ in r["pair"]}
        for j, x in enumerate(r["bad"]):
            near = [k for k, y in enumerate(p["bad"]) if np.hypot(x[0] - y[0], x[1] - y[1]) < 60]
            if len(near) == 1 and sum(np.hypot(p["bad"][near[0]][0] - z[0], p["bad"][near[0]][1] - z[1]) < 60 for z in r["bad"]) == 1:
                yield a.get(near[0]), b.get(j)


if __name__ == "__main__":
    M, exp, allo = load(sys.argv[1], sys.argv[2]); U = possible(); c = Counter(); same = [0, 0]
    for m, rows in M.items():
        for a, b in pairs(rows):
            if a and b:
                same[0] += a == b; same[1] += 1
                if m in U: c[(a in U[m], b in U[m])] += 1
    print("same name on consecutive reads (all matches): %.3f of %d" % (same[0] / same[1], same[1]))
    print("P(wrong | wrong last read) %.3f (n %d)   P(wrong | right last read) %.3f (n %d)" % (
        c[(False, False)] / max(c[(False, False)] + c[(False, True)], 1), c[(False, False)] + c[(False, True)],
        c[(True, False)] / max(c[(True, True)] + c[(True, False)], 1), c[(True, True)] + c[(True, False)]))
