"""Every real attack by the five studied cards in the live logs: where / when it was first seen, what the agent answered, the tower damage after.

    .venv/bin/python research/2026-12-24-placement-sweep/attacks.py OUT.json

Tiles are engine tiles (own side low y). Live y runs the other way: engine y = 32 - y. A first sight counts when that name was not seen for 6 s."""
import collections
import glob
import json
import re
import sys

NAMES = {"hog_rider": "HogRider", "princess": "Princess", "battle_ram": "BattleRam", "royal_hog": "RoyalHogs", "goblin": "GoblinBarrel"}
GAP, LOOK, DMG_S = 6.0, 6.0, 12.0


def matches(path):
    cur = None
    for line in open(path):
        r = json.loads(line)
        if r.get("event") == "match_start":
            if cur: yield cur
            cur = []
        elif "decision" in r:
            cur = [] if cur is None else cur
            cur.append(r)
    if cur: yield cur


def main():
    out = []
    for path in sorted(glob.glob("data/live_logs/*.jsonl"), key=lambda p: p):
        run = re.sub(r".*/|\.jsonl", "", path)
        if run == "battlelog": continue
        for mi, recs in enumerate(matches(path), 1):
            last = {}
            for i, r in enumerate(recs):
                t = r["t_host"]
                es = [u for u in r["reads"]["units"] if u[1] == 1]
                for nm, card in NAMES.items():
                    us = [u for u in es if u[0] == nm]
                    if not us: continue
                    fresh = t - last.get(nm, -99) > GAP
                    last[nm] = t
                    if not fresh: continue
                    y = 32 - sum(u[3] for u in us) / len(us); x = sum(u[2] for u in us) / len(us)
                    if card == "GoblinBarrel" and not (len(us) >= 2 and y < 12): continue      # goblins landing at our towers only
                    after = [q for q in recs[i:] if q["t_host"] - t <= DMG_S]
                    plays = [dict(dt=round(q["t_host"] - t, 2), card=q["decision"].get("card"), x=round(q["decision"]["x"] * 18, 1),
                                  y=round(32 - q["decision"]["y"] * 32, 1), rule=q["decision"].get("rule"), ok=bool(q.get("accepted")))
                             for q in recs[i:] if q["t_host"] - t <= LOOK and q["decision"].get("play") and "x" in q["decision"]]
                    later = sorted({u[0] for q in after for u in q["reads"]["units"] if u[1] == 1 and u[0] != nm and u[4] >= .5})
                    # other enemy bodies near our half in two reads or more within 9 s: the damage is then not this attack's alone
                    cnt = collections.Counter(u[0] for q in after if q["t_host"] - t <= 9 for u in q["reads"]["units"]
                                              if u[1] == 1 and u[0] != nm and u[4] >= .5 and 32 - u[3] < 18.5
                                              and not (card == "BattleRam" and u[0] == "barbarian"))
                    mixed = sorted(k for k, v in cnt.items() if v >= 2)
                    ends = [q["t_host"] - t for q in after]
                    f0, f1 = r["tower_frac"][:3], after[-1]["tower_frac"][:3]
                    out.append(dict(run=run, match=mi, t=r["reads"].get("t_sec"), card=card, x=round(x, 1), y=round(y, 1), n=len(us),
                                    others=[[u[0], round(u[2], 1), round(32 - u[3], 1)] for u in es if u[0] != nm],
                                    own=[[u[0], round(u[2], 1), round(32 - u[3], 1)] for u in r["reads"]["units"] + r["reads"].get("held_units", []) if u[1] == 0],
                                    elixir=r["reads"]["elixir"], hand=r["reads"]["hand"], plays=plays, frac0=f0, later=later, mixed=mixed, span=round(ends[-1], 1),
                                    allowed=r["decision"].get("allowed"), frac1=f1,
                                    lost=[round(a - b, 3) if None not in (a, b) else None for a, b in zip(f0, f1)]))
    json.dump(out, open(sys.argv[1], "w"))
    # tap -> first seen on the board, own cards. Enemy first sight has the same reading delay, so landing = dt + this lag
    lag = collections.defaultdict(list)
    BODY = {"knight": "knight", "tesla": "tesla", "x_bow": "x_bow", "archers": "archer", "skeletons": "skeleton", "electro_spirit": "electro_spirit"}
    for path in glob.glob("data/live_logs/auto2[3-9].jsonl"):
        for recs in matches(path):
            for i, r in enumerate(recs):
                d = r["decision"]
                if not (r.get("accepted") and d.get("card") in BODY and "x" in d): continue
                b, x, y = BODY[d["card"]], d["x"] * 18, d["y"] * 32
                near = lambda q: any(u[1] == 0 and u[0] == b and abs(u[2] - x) < 1.6 and abs(u[3] - y) < 1.6 for u in q["reads"]["units"])
                if near(r): continue
                hit = next((q["t_host"] - r["t_host"] for q in recs[i + 1:i + 12] if near(q)), None)
                if hit is not None and hit < 4: lag[d["card"]].append(hit)
    al = sorted(v for k in lag.values() for v in k)
    print("lag s: n", len(al), "p10/50/90", [round(al[int(len(al) * q)], 2) for q in (.1, .5, .9)], {k: round(sorted(v)[len(v) // 2], 2) for k, v in lag.items()})
    for c in NAMES.values():
        a = [o for o in out if o["card"] == c]; alone = [o for o in a if len(o["others"]) == 0]
        ans = [o for o in a if any(p["ok"] for p in o["plays"])]
        print(c, "attacks", len(a), "| no other enemy seen", len(alone), "| answered within 6 s", len(ans),
              "| first sight row", collections.Counter(round(o["y"]) for o in a).most_common(8),
              "| reply cards", collections.Counter(next(p["card"] for p in o["plays"] if p["ok"]) for o in ans).most_common(7))
        cl = [o for o in alone if (16.4 <= o["y"] <= 18.7 or c == "GoblinBarrel")]
        print("   fresh at the bridge, alone:", len(cl), "| and unmixed for 9 s:", sum(not o["mixed"] for o in cl),
              "| x", sorted(collections.Counter(round(o["x"]) for o in cl).items()), "| first reply dt", sorted(p["dt"] for o in cl for p in [q for q in o["plays"] if q["ok"]][:1])[::4])


main()
