import json, sys, datetime, importlib.util
sys.path.insert(0, "/Users/sebastian/ClashAI")
S = "/private/tmp/claude-502/s/237954705513/scratchpad"
spec = importlib.util.spec_from_file_location("agent_old", f"{S}/agent_5212a3c.py"); old = importlib.util.module_from_spec(spec)
sys.modules["agent_old"] = old; spec.loader.exec_module(old)
from pipeline.live import agent as new
ms = [json.loads(l)["time"] for l in open("data/live_logs/auto23.jsonl") if '"match_start"' in l]
bl = sorted((json.loads(l) for l in open("data/live_logs/battlelog.jsonl")), key=lambda b: b["battleTime"])
ts = lambda b: datetime.datetime.strptime(b["battleTime"], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=datetime.timezone.utc).timestamp()
tot = {"old": [0, 0, 0], "new": [0, 0, 0]}
for m in [int(x) for x in sys.argv[1:]]:
    rows = [json.loads(l) for l in open(f"{S}/dump/{m}.jsonl")]
    b = next(b for b in bl if ts(b) > ms[m - 1])
    for name, T in (("old", old.TowerTracker()), ("new", new.TowerTracker(my_king_max=new.MY_KING_FULL))):
        false_rubble = 0; dead = [False] * 6
        for k, r in enumerate(rows):
            frac, alive = T.update(r["hp"], r["ms"] / 1000)
            for i in range(6):
                if dead[i] and alive[i]:
                    false_rubble += 1                          # called dead, then a read brought it back
                dead[i] = not alive[i]
        ok = 0
        for side, idx in (("team", (0, 1, 2)), ("opponent", (3, 4, 5))):
            p = b[side][0]; K = p["kingTowerHitPoints"]; pr = sorted(p.get("princessTowersHitPoints") or [])
            k_ = frac[idx[0]] * T.max[idx[0]]
            ps = sorted(round(frac[i] * T.max[i]) for i in idx[1:] if alive[i])
            good = abs(k_ - K) <= 60 and len(ps) == len(pr) and all(abs(a - c) <= 120 for a, c in zip(ps, pr))
            ok += good
            if not good: print(f"  m{m} {name} {side[:3]} truth K {K} {pr} | tracker K {round(k_)} {ps}")
        tot[name][0] += ok; tot[name][1] += 2; tot[name][2] += false_rubble
        print(f"m{m} {name}: sides ok {ok}/2, revived after dead-call {false_rubble}")
print({k: f"sides ok {v[0]}/{v[1]}, revivals {v[2]}" for k, v in tot.items()})
