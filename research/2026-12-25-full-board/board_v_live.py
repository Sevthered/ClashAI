"""Can the simulator tell what a FULL board does to our towers? Real boards mid-fight, our real plays, the next W seconds, against the damage read live.

    1. .venv/bin/python board_v_live.py windows    2. ROYALE_RUNTIME=unpinned-linux SIMPYTHON board_v_live.py run    3. .venv/bin/python board_v_live.py report

The logged enemy positions are already led LEAD = 1.3 s ahead (agent.py), so a fight starts at t + 1.3 with the tower HP read then; a play decided dt after the read lands at dt + DELAY - 1.3.
Windows: no new enemy card (the agent's own detector) until the end; one per W + 2 s. HP is not read by the agent: every body is given the same share, several shares are tried."""
import collections
import json
import random
import statistics as st
import sys

BODY = dict(archer="Archer", balloon="Balloon", bandit="Assassin", barbarian="Barbarian", barbarian_hut="BarbarianHut", bat="Bat", battle_healer="BattleHealer", battle_ram="BattleRam", bomb_tower="BombTower", bomber="Bomber",
            bowler="Bowler", brawler="GoblinBrawler", cannon="Cannon", cannon_cart="MovingCannon", dark_prince="DarkPrince", dart_goblin="BlowdartGoblin", electro_dragon="ElectroDragon", electro_giant="ElectroGiant", electro_spirit="ElectroSpirit",
            electro_wizard="ElectroWizard", elite_barbarian="AngryBarbarian", elixir_golem_large="ElixirGolem1", elixir_golem_medium="ElixirGolem2", elixir_golem_small="ElixirGolem4", executioner="AxeMan", fire_spirit="FireSpirits",
            firecracker="Firecracker", fisherman="Fisherman", flying_machine="DartBarrell", furnace="Furnace_rework", giant="Giant", giant_skeleton="GiantSkeleton", goblin="Goblin_Stab", goblin_cage="GoblinCage", goblin_hut="GoblinHut_Rework", golden_knight="GoldenKnight",
            golem="Golem", golemite="Golemite", guard="SkeletonWarrior", heal_spirit="HealSpirit", hog="VoodooHog", hog_rider="HogRider", baby_dragon="BabyDragon", hunter="Hunter", ice_golem="IceGolemite", ice_spirit="IceSpirits", ice_wizard="IceWizard",
            inferno_dragon="InfernoDragon", inferno_tower="InfernoTower", knight="Knight", lava_hound="LavaHound", lava_pup="LavaPups", little_prince="LittlePrince", lumberjack="RageBarbarian", magic_archer="EliteArcher", mega_knight="MegaKnight", mega_minion="MegaMinion",
            mighty_miner="MightyMiner", miner="Miner", minion="Minions", minipekka="MiniPekka", monk="Monk", mortar="Mortar", mother_witch="WitchMother", musketeer="Musketeer", night_witch="DarkWitch", pekka="Pekka", phoenix_egg="PhoenixEgg", phoenix_large="Phoenix",
            phoenix_small="PhoenixNoRespawn", prince="Prince", princess="Princess", ram_rider="Ram", rascal_boy="RascalBoy", rascal_girl="RascalGirl", royal_ghost="Ghost", royal_giant="RoyalGiant", royal_guardian="ChampionGuard", royal_hog="RoyalHog", royal_recruit="Recruit",
            skeleton="Skeleton", skeleton_dragon="SkeletonDragon", skeleton_king="SkeletonKing", sparky="ZapMachine", spear_goblin="SpearGoblin", tesla="Tesla", tombstone="Tombstone", valkyrie="Valkyrie", wall_breaker="Wallbreaker", witch="Witch", wizard="Wizard", x_bow="Xbow",
            zappy="MiniZapMachine", berserker="Berserker", goblin_demolisher="GoblinDemolisher", goblin_giant="GoblinGiant", goblin_machine="GoblinMachine", rune_giant="GiantBuffer", skeleton_barrel="SkeletonBalloon", spirit_empress="MergeMaiden_Normal", spirit_empress_mounted="MergeMaiden_Mounted")
OWN = {"knight": "Knight", "archer": "Archer", "tesla": "Tesla", "x_bow": "Xbow", "skeleton": "Skeletons", "electro_spirit": "ElectroSpirit"}
SIM = {"knight": "Knight", "archers": "Archer", "tesla": "Tesla", "x_bow": "Xbow", "skeletons": "Skeletons", "electro_spirit": "ElectroSpirit", "the_log": "Log", "fireball": "Fireball"}
LV = {"Knight": 12, "Archer": 11, "Tesla": 10, "Xbow": 11, "Skeletons": 9, "ElectroSpirit": 8, "Log": 11, "Fireball": 10}
LEAD, KING, PRINCESS = 1.3, 4824, 2534
W = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[0].endswith("board_v_live.py") else 6.0
clamp = lambda x, y: [min(max(x, .6), 17.4), min(max((14.4 if y < 16 else 17.6) if 14.9 < y < 17.1 and not (2 < x < 5 or 13 < x < 16) else y, .6), 31.4)]


def windows():
    sys.path.insert(0, "research/2026-12-22-full-review/scripts/live")
    import lib
    out = []
    for run in ["auto23", "auto24", "auto25", "auto26", "auto27", "auto28", "auto29", "auto30"]:
        for m in lib.load(run):
            R = [r for r in m["recs"] if r["reads"]["t_sec"] is not None]
            if len(R) < 100: continue
            T = [r["t_host"] for r in R]; last = -99
            for i, r in enumerate(R):
                foes = [u for u in r["reads"]["units"] if u[1] == 1 and u[4] >= .4 and u[0] in BODY]
                if T[i] - last < W + 2 or not any(32 - u[3] <= 18.7 for u in foes): continue
                end = T[i] + LEAD + W; J = [j for j in range(i, len(R)) if T[j] <= end]
                if T[J[-1]] < end - .8 or J[-1] + 1 >= len(R): continue
                t0 = r["reads"]["t_sec"]
                if any(p[0] > t0 + .2 for j in J for p in R[j].get("opp_plays", [])): continue
                a = R[min((j for j in J if T[j] >= T[i] + LEAD - .25), default=J[-1])]["tower_frac"]; b = R[J[-1]]["tower_frac"]
                if None in a[1:3] or None in b[1:3]: continue
                hp = [round((1 if a[0] is None else a[0]) * KING), round(a[1] * PRINCESS), round(a[2] * PRINCESS)]
                live = sum(max(0, (x if x is not None else 1) - (y if y is not None else 1)) * k for x, y, k in zip(a[:3], b[:3], (KING, PRINCESS, PRINCESS)))
                plays = [[R[j]["decision"]["card"], R[j]["decision"]["x"] * 18, 32 - R[j]["decision"]["y"] * 32, T[j] - T[i]] for j in J if R[j]["decision"]["play"] and R[j].get("accepted") and R[j]["decision"].get("card") in SIM and T[j] <= end - 1.5]
                own = [u for u in r["reads"]["units"] + r["reads"].get("held_units", []) if u[1] == 0 and u[0] in OWN]
                seen = {u[0] for u in foes}; late = collections.Counter(u[0] for j in J for u in R[j]["reads"]["units"] if u[1] == 1 and u[4] >= .6 and u[0] not in seen)
                out.append(dict(run=run, match=m["n"], t=t0, foes=[[BODY[u[0]], *clamp(u[2], 32 - u[3])] for u in foes], names=sorted(seen), own=[[OWN[u[0]], *clamp(u[2], 32 - u[3])] for u in own], hp=hp, up=[int(f is None or f > 0) for f in a[3:6]], live=round(live), plays=plays,
                                late=[k for k, v in late.items() if v >= 2])); last = T[i]
    json.dump(out, open(f"data/board_windows_{W:.0f}.json", "w")); c = collections.Counter(min(4, len(o["names"])) for o in out)
    print(len(out), "windows; enemy cards on the board:", dict(sorted(c.items())), "| some damage in", sum(o["live"] > 50 for o in out), "| mean live", round(st.mean(o["live"] for o in out)))


def fight(o, delay=1.6, share=1.0, plays=True, level=10):
    return dict(enemy=None, at=None, enemy_level=level, levels=LV, tower_level=9, tower_hp=o["hp"], foe_towers=o["up"], own=o["own"], foes=[[*f, share] for f in o["foes"]], until=round(W * 20),
                plays=[[SIM[c], x, y, max(0, round((dt + delay - LEAD) * 20))] for c, x, y, dt in o["plays"]] if plays else [])


ARMS = [("full HP", dict()), ("75% HP", dict(share=.75)), ("50% HP", dict(share=.5)), ("35% HP", dict(share=.35)), ("50% HP, delay 1.2", dict(share=.5, delay=1.2)), ("50% HP, delay 2.0", dict(share=.5, delay=2.0)), ("50% HP, without our plays", dict(share=.5, plays=False)), ("full HP, without our plays", dict(plays=False))]


def run():
    sys.path.insert(0, ".")
    import multiprocessing as mp
    from pipeline.live import defence_sim as D
    O = json.load(open(f"data/board_windows_{W:.0f}.json"))
    with mp.Pool(8) as p: v = p.map(D._fight, [fight(o, **k) for _, k in ARMS for o in O], chunksize=8)
    json.dump({n: v[i * len(O):(i + 1) * len(O)] for i, (n, _) in enumerate(ARMS)}, open(f"data/board_sim_{W:.0f}.json", "w")); print(len(v), "fights; failed", sum(x is None for x in v))


def report():
    O, S = json.load(open(f"data/board_windows_{W:.0f}.json")), json.load(open(f"data/board_sim_{W:.0f}.json"))
    def rk(v):
        o = sorted(range(len(v)), key=v.__getitem__); r = [0.0] * len(v); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
            for k in range(i, j + 1): r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    corr = lambda a, b: st.correlation(rk(a), rk(b)) if len(set(a)) > 1 else float("nan")
    for name, I in (("one enemy card", [i for i, o in enumerate(O) if len(o["names"]) == 1]), ("two", [i for i, o in enumerate(O) if len(o["names"]) == 2]), ("three or more", [i for i, o in enumerate(O) if len(o["names"]) >= 3]),
                    ("two or more, nobody new seen later", [i for i, o in enumerate(O) if len(o["names"]) >= 2 and not o["late"]])):
        L = [O[i]["live"] for i in I]; print(f"\n{name}: n {len(I)}, live mean {st.mean(L):.0f} | rank corr of live with: number of bodies {corr([len(O[i]['foes']) for i in I], L):.2f}")
        for arm, v in S.items():
            K = [i for i in I if v[i] is not None]; x, y = [v[i] for i in K], [O[i]["live"] for i in K]
            print(f"   {arm:28s} sim {st.mean(x):5.0f} | rank corr {corr(x, y):.2f} | mean abs error {st.mean(abs(a - b) for a, b in zip(x, y)):4.0f} (always the mean: {st.mean(abs(b - st.mean(y)) for b in y):.0f})")


def reply():
    """Is the simulated effect of OUR plays real? live = a + b * (sim without our plays) - c * (what the sim says our plays save): c near b = real, c near 0 = the sim's verdict on our plays is noise.
    Windows with a play of ours; 95% intervals by resampling whole matches."""
    import numpy as np
    O, S = json.load(open(f"data/board_windows_{W:.0f}.json")), json.load(open(f"data/board_sim_{W:.0f}.json"))
    for share in ("full HP", "50% HP"):
        x1, x0 = S[share], S[share + ", without our plays"]
        for name, f in (("one enemy card", lambda o: len(o["names"]) == 1), ("two or more", lambda o: len(o["names"]) >= 2), ("two or more, nobody new", lambda o: len(o["names"]) >= 2 and not o["late"])):
            I = [i for i, o in enumerate(O) if o["plays"] and f(o) and None not in (x1[i], x0[i])]
            A = np.array([[1, x0[i], x0[i] - x1[i]] for i in I], float); y = np.array([O[i]["live"] for i in I], float); g = [(O[i]["run"], O[i]["match"]) for i in I]
            fit = lambda k: np.linalg.lstsq(A[k], y[k], rcond=None)[0]; b = fit(np.arange(len(I))); M = collections.defaultdict(list); [M[v].append(k) for k, v in enumerate(g)]; ks = list(M); rng = random.Random(0); B = []
            for _ in range(1000):
                k = [j for m in rng.choices(ks, k=len(ks)) for j in M[m]]; B.append(fit(np.array(k)))
            B = np.array(B); q = lambda j, sg=1: "[%.2f, %.2f]" % tuple(np.percentile(sg * B[:, j], [2.5, 97.5]))
            sv = [i for i in I if x0[i] - x1[i] > 200]; no = [i for i in I if x0[i] > 200 and x0[i] - x1[i] <= 50]
            print(f"W {W:.0f} {share:8s} {name:24s} n {len(I):3d}: threat weight b {b[1]:.2f} {q(1)} | our plays' effect c {-b[2]:.2f} {q(2, -1)} | sim says our play helped > 200: live {st.mean(O[i]['live'] for i in sv) if sv else 0:.0f} of {st.mean(x0[i] for i in sv) if sv else 0:.0f} threatened (n {len(sv)}); did not help: live {st.mean(O[i]['live'] for i in no) if no else 0:.0f} of {st.mean(x0[i] for i in no) if no else 0:.0f} (n {len(no)})")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
