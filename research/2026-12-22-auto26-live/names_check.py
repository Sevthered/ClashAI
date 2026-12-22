"""auto27 (--name-fix): enemy names the opponent's official deck can / cannot make, before and after the namer; auto26 as read.
usage: names_check.py"""
import bisect, collections, datetime as dt, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline.live.perception import game_data
C = game_data()["cards"]; key = lambda n: n.lower().replace(".", "").replace("-", "_").replace(" ", "_")
fix = {"pekka": "pekka", "mini_pekka": "mini_pekka"}
def units(deck):
    U, un = set(), []
    for n in deck:
        k = key(n); c = C.get(k) or C.get(k.replace("the_", "")) or C.get(k.replace("_", ""))
        if c is None: un.append(n); continue
        U |= set(c.get("units") or [])
    return U, un
tm = lambda b: dt.datetime.strptime(b["battleTime"], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=dt.timezone.utc).timestamp()
B = sorted((tm(b), [c["name"] for c in b["opponent"][0]["cards"]], b["opponent"][0]["name"]) for b in map(json.loads, open(ROOT / "data/live_logs/battlelog.jsonl")))
for run in ("auto26", "auto27"):
    M, cur = [], None
    for r in map(json.loads, open(ROOT / f"data/live_logs/{run}.jsonl")):
        if r.get("event") == "match_start": cur = (r["time"], []); M.append(cur)
        elif "decision" in r and cur: cur[1].append(r)
    tot = collections.Counter(); ch = collections.Counter(); pairs = collections.Counter()
    for t0, R in M:
        k = bisect.bisect_left([b[0] for b in B], t0)
        if len(R) < 20 or k >= len(B): continue
        U, un = units(B[k][1])
        if un: print("no unit list for", un)
        for r in R:
            now = [u[0] for u in r["reads"]["units"] if u[1] == 1]; ren = r.get("renamed") or []
            tot["n"] += len(now); tot["after ok"] += sum(x in U for x in now); left = list(now); before = 0
            for a, b in ren:
                ch[("ok" if a in U else "impossible") + " -> " + ("ok" if b in U else "impossible")] += 1
                if a in U and b in U: pairs[(a, b)] += 1
                if b in left: left.remove(b); before += a in U
            tot["before ok"] += before + sum(x in U for x in left)
    print(run, "enemy reads", tot["n"], "| deck can make the name: read %.3f, used %.3f" % (tot["before ok"] / tot["n"], tot["after ok"] / tot["n"]))
    if ch: print("   renames", dict(ch)); print("   possible -> other possible, top:", pairs.most_common(10))
