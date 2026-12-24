"""Held-out check of the production simulator (pipeline/live/defence_sim.py): the agent's real replies to lone attacks, simulated, against the damage read live.
The 1.8 s landing delay was fitted on Hog Rider / Princess / Battle Ram / Royal Hogs; every other attacker here is new to it.
    1. .venv/bin/python sim_v_live.py levels      2. ROYALE_RUNTIME=unpinned-linux SIMPYTHON sim_v_live.py run      3. .venv/bin/python sim_v_live.py report"""
import collections
import json
import statistics as st
import sys

LV = {"knight": 12, "archers": 11, "tesla": 10, "x_bow": 11, "skeletons": 9, "electro_spirit": 8, "the_log": 11, "fireball": 10}
SIM = {"knight": "Knight", "archers": "Archer", "tesla": "Tesla", "x_bow": "Xbow", "skeletons": "Skeletons", "electro_spirit": "ElectroSpirit", "the_log": "Log", "fireball": "Fireball"}
BODY = {"knight": "Knight", "archer": "Archer", "tesla": "Tesla", "x_bow": "Xbow", "skeleton": "Skeletons", "electro_spirit": "ElectroSpirit"}
FITTED = {"HogRider", "Princess", "BattleRam", "RoyalHogs"}; LAG = 1.8; KING, PRINCESS = 4824, 2534


def fight(o, plays, lag=LAG, dt=0, lv=11):
    hp = [KING] + [round((1.0 if f is None else f) * PRINCESS) for f in o["frac0"][1:]]
    if o["frac0"][0] is not None: hp[0] = round(o["frac0"][0] * KING)
    return dict(enemy=o["card"], at=[min(max(int(o["x"]), 1), 16) + .5, 17.5], enemy_level=lv, levels={SIM[k]: v for k, v in LV.items()}, tower_level=9, tower_hp=hp,
                until=240, own=[[BODY[n], min(max(x, .6), 17.4), (14.4 if y < 16 else 17.6) if 14.9 < y < 17.1 else min(max(y, .6), 31)] for n, x, y in o["own"] if n in BODY],
                plays=[[SIM[c], x, y, round((t + lag) * 20) + dt] for c, x, y, t in plays])


def real(o):
    seen, p = set(), []
    for q in o["plays"]:
        if q["ok"] and q["card"] in SIM and q["card"] not in seen and len(p) < 4: seen.add(q["card"]); p.append((q["card"], q["x"], q["y"], q["dt"]))
    return p


if __name__ == "__main__":
    A = json.load(open("data/lone_attacks.json"))
    if sys.argv[1] == "levels":
        c = collections.defaultdict(collections.Counter)
        for line in open("data/live_logs/battlelog.jsonl"):
            b = json.loads(line)
            if b["type"] == "PvP":
                for k in b["opponent"][0]["cards"]: c[k["name"]][k["level"] + 16 - k["maxLevel"]] += 1
        t = collections.Counter(); [t.update(v) for v in c.values()]; print("all opponent cards", sorted(t.items())); print({k: v.most_common(1)[0][0] for k, v in c.items() if sum(v.values()) >= 5})
    elif sys.argv[1] == "run":
        sys.path.insert(0, ".")
        import multiprocessing as mp
        from pipeline.live import defence_sim as D
        jobs = [(i, lag, dt) for i, o in enumerate(A) for lag in (1.2, 1.5, 1.8, 2.1, 2.4) for dt in (-5, 0, 5)] + [(i, None, 0) for i in range(len(A))]
        with mp.Pool(8) as p: v = p.map(D._fight, [fight(A[i], real(A[i]) if lag else [], lag or LAG, dt) for i, lag, dt in jobs], chunksize=8)
        json.dump([[*j, x] for j, x in zip(jobs, v)], open("data/sim_v_live.json", "w")); print(len(v), "fights, not set up:", sum(x is None for x in v))
    else:
        S, N = collections.defaultdict(list), {}
        for i, lag, dt, v in json.load(open("data/sim_v_live.json")):
            if v is None: continue
            if lag is None: N[i] = v
            else: S[(i, lag)].append(v)
        live = {i: (max(0, o["lost"][1]) + max(0, o["lost"][2])) * PRINCESS + max(0, o["lost"][0]) * KING for i, o in enumerate(A) if None not in o["lost"]}
        rk = lambda v: [sorted(v).index(a) + (v.count(a) - 1) / 2 for a in v]
        ok = [i for i, o in enumerate(A) if i in live and o["span"] >= 9 and not o["mixed"] and (i, 1.8) in S]
        for name, I in (("fitted cards", [i for i in ok if A[i]["card"] in FITTED]), ("NEW cards", [i for i in ok if A[i]["card"] not in FITTED])):
            for lag in (1.2, 1.5, 1.8, 2.1, 2.4):
                x, y = [st.mean(S[(i, lag)]) for i in I], [live[i] for i in I]
                print(f"{name:13s} n {len(I)} lag {lag}: sim {st.mean(x):4.0f} live {st.mean(y):4.0f} undefended {st.mean(N[i] for i in I):4.0f} | rank corr {st.correlation(rk(x), rk(y)):.2f} | mean abs error {st.mean(abs(a - b) for a, b in zip(x, y)):.0f}")
            for n, f in (("sim fine <= 150", lambda s: s <= 150), ("150-500", lambda s: 150 < s <= 500), ("bad > 500", lambda s: s > 500)):
                v = [live[i] for i in I if f(st.mean(S[(i, 1.8)]))]; print(f"      {n:16s} n {len(v):3d} live damage mean {st.mean(v) if v else 0:.0f}")
        print("\nper card (clean): n, sim, live, undefended"); G = collections.defaultdict(list); [G[A[i]["card"]].append(i) for i in ok]
        for c, I in sorted(G.items(), key=lambda k: -len(k[1])): print(f"   {c:16s} {len(I):3d} {st.mean(st.mean(S[(i, 1.8)]) for i in I):5.0f} {st.mean(live[i] for i in I):5.0f} {st.mean(N[i] for i in I):5.0f}")
