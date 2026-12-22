"""Tracked "complete" opponent decks vs the official battle log (battleTime = match END: first battle after the start)."""
import json, re
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
nm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower().replace("the log", "log").replace("the_log", "log"))
B = {}
for l in open(ROOT / "data/live_logs/battlelog.jsonl"):
    d = json.loads(l); d = d.get("battle", d)
    if "battleTime" in d and d.get("opponent"):
        t = datetime.strptime(d["battleTime"], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc).timestamp()
        B[t] = {nm(c["name"]) for c in d["opponent"][0]["cards"]}
n = comp = right = gb = gb_missed = 0; cards = 0
for run in (23, 24, 25):
    st, last, S = None, None, []
    for l in open(ROOT / f"data/live_logs/auto{run}.jsonl"):
        d = json.loads(l)
        if d.get("event") == "match_start": st = d["time"]; last = None; S.append([st, None, None])
        elif "opp_cycle" in d and S:
            S[-1][1] = d["opp_cycle"]
            if d["opp_cycle"]["complete"] and S[-1][2] is None: S[-1][2] = d["reads"]["t_sec"]
    for i, (t0, c, tc) in enumerate(S):
        end = [t for t in B if t0 < t < t0 + 420]
        if not c or not end: continue
        real = B[min(end)]; n += 1; got = {nm(x) for x in c["deck"]}
        has = "goblinbarrel" in real; gb += has
        if c["complete"]:
            comp += 1; k = len(got & real); cards += k; right += k == 8
            miss = has and "goblinbarrel" not in got; gb_missed += miss
            print(run, i, f"complete at t={tc:.0f}s, {k}/8 right", "REAL GOBLIN BARREL, GATED OFF" if miss else "")
print(f"matched {n}; complete decks {comp}, fully right {right}, mean right cards {cards / max(comp, 1):.1f}/8; opponents with Goblin Barrel {gb}, of those marked complete without it {gb_missed}")
