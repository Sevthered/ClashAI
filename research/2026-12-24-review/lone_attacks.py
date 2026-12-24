"""Every lone attack in the live logs, any enemy troop: first seen at the river's edge (row 16.4-18.7), not seen for 6 s before, no other enemy body on the board.
Same rules as placement-sweep/attacks.py, same record layout, `card` = the simulator's name.   .venv/bin/python lone_attacks.py OUT.json"""
import collections
import glob
import json
import re
import sys

sys.path.insert(0, "research/2026-12-24-placement-sweep")
sys.argv, OUT = [sys.argv[0], "/dev/null"], sys.argv[1]
CARD = {"hog_rider": ("HogRider", 1), "princess": ("Princess", 1), "battle_ram": ("BattleRam", 1), "royal_hog": ("RoyalHogs", 4), "minipekka": ("MiniPekka", 1), "knight": ("Knight", 1), "valkyrie": ("Valkyrie", 1),
        "prince": ("Prince", 1), "dark_prince": ("DarkPrince", 1), "mega_knight": ("MegaKnight", 1), "pekka": ("Pekka", 1), "giant": ("Giant", 1), "royal_giant": ("RoyalGiant", 1), "golem": ("Golem", 1), "bandit": ("Assassin", 1),
        "witch": ("Witch", 1), "wizard": ("Wizard", 1), "musketeer": ("Musketeer", 1), "bowler": ("Bowler", 1), "balloon": ("Balloon", 1), "baby_dragon": ("BabyDragon", 1), "barbarian": ("Barbarians", 5),
        "elite_barbarian": ("AngryBarbarians", 2), "dart_goblin": ("BlowdartGoblin", 1), "electro_wizard": ("ElectroWizard", 1), "royal_ghost": ("Ghost", 1), "ram_rider": ("RamRider", 1), "inferno_dragon": ("InfernoDragon", 1),
        "firecracker": ("Firecracker", 1), "goblin_giant": ("GoblinGiant", 1), "giant_skeleton": ("GiantSkeleton", 1), "lumberjack": ("RageBarbarian", 1), "magic_archer": ("EliteArcher", 1), "executioner": ("AxeMan", 1), "hunter": ("Hunter", 1),
        "electro_giant": ("ElectroGiant", 1), "mighty_miner": ("MightyMiner", 1), "mega_minion": ("MegaMinion", 1), "ice_golem": ("IceGolemite", 1), "wall_breaker": ("Wallbreakers", 2), "skeleton_barrel": ("SkeletonBalloon", 1), "electro_dragon": ("ElectroDragon", 1)}
GAP = 6.0


def matches(path):
    cur = None
    for line in open(path):
        r = json.loads(line)
        if r.get("event") == "match_start":
            if cur: yield cur
            cur = []
        elif "decision" in r: cur = [] if cur is None else cur; cur.append(r)
    if cur: yield cur


out, nm = [], 0
for path in sorted(glob.glob("data/live_logs/*.jsonl")):
    run = re.sub(r".*/|\.jsonl", "", path)
    if run == "battlelog": continue
    for mi, recs in enumerate(matches(path), 1):
        last = {}; nm += len(recs) > 100
        for i, r in enumerate(recs):
            t = r["t_host"]; es = [u for u in r["reads"]["units"] if u[1] == 1]
            for nm_ in {u[0] for u in es}:
                fresh = t - last.get(nm_, -99) > GAP; last[nm_] = t
                if nm_ not in CARD or not fresh or any(u[0] != nm_ for u in es): continue
                us = [u for u in es if u[0] == nm_]; y = 32 - sum(u[3] for u in us) / len(us); x = sum(u[2] for u in us) / len(us)
                if not 16.4 <= y <= 18.7: continue
                after = [q for q in recs[i:] if q["t_host"] - t <= 12]
                plays = [dict(dt=round(q["t_host"] - t, 2), card=q["decision"].get("card"), x=round(q["decision"]["x"] * 18, 1), y=round(32 - q["decision"]["y"] * 32, 1), rule=q["decision"].get("rule"), ok=bool(q.get("accepted")))
                         for q in after if q["t_host"] - t <= 6 and q["decision"].get("play") and "x" in q["decision"]]
                cnt = collections.Counter(u[0] for q in after if q["t_host"] - t <= 9 for u in q["reads"]["units"] if u[1] == 1 and u[0] != nm_ and u[4] >= .5 and 32 - u[3] < 18.5 and not (nm_ == "battle_ram" and u[0] == "barbarian"))
                f0, f1 = r["tower_frac"][:3], after[-1]["tower_frac"][:3]
                out.append(dict(run=run, match=mi, t=r["reads"].get("t_sec"), card=CARD[nm_][0], x=round(x, 1), y=round(y, 1), n=len(us), want=CARD[nm_][1], others=[],
                                own=[[u[0], round(u[2], 1), round(32 - u[3], 1)] for u in r["reads"]["units"] + r["reads"].get("held_units", []) if u[1] == 0], elixir=r["reads"]["elixir"], hand=r["reads"]["hand"], plays=plays,
                                frac0=f0, frac1=f1, mixed=sorted(k for k, v in cnt.items() if v >= 2), span=round(after[-1]["t_host"] - t, 1), lost=[round(a - b, 3) if None not in (a, b) else None for a, b in zip(f0, f1)]))
json.dump(out, open(OUT, "w"))
c = collections.Counter(o["card"] for o in out); cl = collections.Counter(o["card"] for o in out if not o["mixed"] and o["span"] >= 9)
print(nm, "matches,", len(out), "lone attacks =", round(len(out) / nm, 2), "a match;", sum(cl.values()), "clean for 9 s"); print({k: (v, cl[k]) for k, v in c.most_common()})
