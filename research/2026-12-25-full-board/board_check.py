"""The defence check on full boards, offline: at every real play of the agent with an enemy on our side, would the model's other choices have lost less?

    1. .venv/bin/python board_check.py candidates CKPT TAU TAG     2. ROYALE_RUNTIME=unpinned-linux SIMPYTHON board_check.py run TAG     3. .venv/bin/python board_check.py report TAG

Needs both=True fights, which run the whole horizon (2026-12-25 review: they once stopped at the first fallen tower or the last enemy).
Chooser: the board as read, every body at SEE_HP of its HP. Judge: 8 worlds it did not see (each body's HP share 0.3-1, moved up to a tile, one in ten missing, landing +-0.25 s, enemy level +-1).
HELD=1 also puts down enemies carried through a lost read; JUDGES=n worlds instead of 8.
Horizon H seconds. Damage is the simulator's, so it is also given discounted by EFFECT = 0.32, the share of a simulated reply effect that showed up live (board_v_live.py reply 9)."""
import collections
import json
import os
import random
import statistics as st
import sys

sys.path[:0] = [".", "research/2026-12-25-full-board"]
import board_v_live as B  # noqa: E402

H, SEE_HP, EFFECT, DELAY = 10.0, 0.7, 0.32, 1.6
HELD, JUDGES = os.environ.get("HELD") == "1", int(os.environ.get("JUDGES", 8))          # HELD: enemies carried through a lost read are put on the board too
COST = {"knight": 3, "archers": 3, "tesla": 4, "x_bow": 6, "skeletons": 1, "electro_spirit": 1, "the_log": 2, "fireball": 4}


def candidates(ckpt, tau, tag):
    sys.path[:0] = ["research/2026-12-22-full-review/scripts/live"]
    import lib
    import torch
    torch.set_num_threads(4)
    import pipeline.live.agent as A
    from pipeline.live.perception import Detection, Perception, Reads
    pol, key, out, nm = A.LivePolicy(ckpt, tau=float(tau)), Perception(A.XBOW30_BAB).key_of, [], 0
    for run in ["auto23", "auto24", "auto25", "auto26", "auto27", "auto28", "auto29", "auto30"]:
        for m in lib.load(run):
            R = [r for r in m["recs"] if r["reads"]["t_sec"] is not None]
            if len(R) < 100: continue
            nm += 1; pol.new_match()
            for i, r in enumerate(R):
                X, q = r["reads"], r["decision"]; took = q["play"] and r.get("accepted")
                foes = [u for u in X["units"] + (X.get("held_units", []) if HELD else []) if u[1] == 1 and u[4] >= .4 and u[0] in B.BODY]
                if took and q.get("rule") not in ("barrel", "threat") and any(32 - u[3] <= 18.7 for u in foes):
                    us = [Detection(key.get(u[0]), u[1], u[2] / 18, u[3] / 32, u[4], u[0], held=h) for L, h in ((X["units"], False), ([u for u in X.get("held_units", []) if u[1] == 1], True)) for u in L]
                    x = Reads(True, X["timer_text"], X["timer_conf"], X["t_sec"], X["elixir"], X["hand"], X["ready"], X["next_card"], X["tower_hp"], us)
                    pol.show_own(x); fr = r["tower_frac"]; pol.prev_hand = list(R[i - 1]["reads"]["hand"]) if i else None; d = pol.decide(x, fr, [f is None or f > 0 for f in fr], q.get("opp_elixir", 5.8)); pol._pending = []
                    if d["play"]:
                        own = [u for u in X["units"] + X.get("held_units", []) if u[1] == 0 and u[0] in B.OWN]; hp = [round((1 if f is None else f) * k) for f, k in zip(fr[:3], (B.KING, B.PRINCESS, B.PRINCESS))]
                        out.append(dict(run=run, match=m["n"], t=X["t_sec"], elixir=X["elixir"], hp=hp, up=[int(f is None or f > 0) for f in fr[3:6]], foes=[[B.BODY[u[0]], *B.clamp(u[2], 32 - u[3])] for u in foes], names=sorted({u[0] for u in foes}),
                                        own=[[B.OWN[u[0]], *B.clamp(u[2], 32 - u[3])] for u in own], model=[d["card"], d["x"] * 18, 32 - d["y"] * 32], opts=[[o["card"], o["x"], o["y"]] for o in pol.options(x)]))
                else:
                    pol.board(Reads(True, X["timer_text"], X["timer_conf"], X["t_sec"], X["elixir"], X["hand"], X["ready"], X["next_card"], X["tower_hp"], []), r["tower_frac"], [True] * 6)
                if took: pol.done.append((q["tick"], q["slot"], q["x"], q["y"])); pol._slot_played(q["hand_pos"], q["card"])
    json.dump(dict(matches=nm, moments=out), open(f"data/board_cands_{tag}.json", "w")); print(nm, "matches,", len(out), "plays with an enemy on our side =", round(len(out) / nm, 1), "a match;", round(st.mean(len(o["opts"]) for o in out), 1), "choices each")


def job(j):
    from pipeline.live import defence_sim as D
    o, seed = j; rng = random.Random(seed)
    worlds = [([[*f, SEE_HP] for f in o["foes"]], k, 10) for k in (1, 6, 11)]
    for _ in range(JUDGES):
        fo = [[n, min(max(x + rng.uniform(-1, 1), .6), 17.4), min(max(y + rng.uniform(-1, 1), .6), 31.4), rng.uniform(.3, 1)] for n, x, y in o["foes"] if rng.random() > .1]
        worlds.append(([[n, *B.clamp(x, y), s] for n, x, y, s in fo], max(0, 6 + rng.randint(-5, 5)), 10 + rng.choice((-1, 0, 0, 1))))
    res = []
    for p in [None, o["model"], *o["opts"]]:
        v = []
        for foes, k, lv in worlds:
            f = dict(enemy=None, at=None, enemy_level=lv, levels=B.LV, tower_level=9, tower_hp=o["hp"], foe_towers=o["up"], own=o["own"], foes=foes, until=round(H * 20), both=True, strict=True, plays=[[B.SIM[p[0]], p[1], p[2], k]] if p else [])
            v.append(D._fight(f))
        res.append(v)
    return res


def run(tag):
    import multiprocessing as mp
    D = json.load(open(f"data/board_cands_{tag}.json"))["moments"]
    with mp.Pool(8) as p: v = p.map(job, [(o, i) for i, o in enumerate(D)], chunksize=2)
    json.dump(v, open(f"data/board_out_{tag}.json", "w")); print(len(v), "moments,", sum(len(a) * (3 + JUDGES) for a in v), "fights")


def report(tag):
    C = json.load(open(f"data/board_cands_{tag}.json")); V = json.load(open(f"data/board_out_{tag}.json")); D, nm = C["moments"], C["matches"]; rows = []
    for o, v in zip(D, V):
        see = [None if None in a[:3] else [st.mean(x[k] for x in a[:3]) for k in (0, 1)] for a in v]; jud = [None if None in a[3:] else [st.mean(x[k] for x in a[3:]) for k in (0, 1)] for a in v]
        if None in (see[0], see[1], jud[0], jud[1]): continue
        rows.append((o, see, jud))
    print(f"{len(rows)} of {len(D)} moments usable, {nm} matches")
    for name, f in (("one enemy card", lambda o: len(o["names"]) == 1), ("two or more", lambda o: len(o["names"]) >= 2)):
        for gain in (300, 600):
            G = [r for r in rows if f(r[0])]; sw = []
            for o, see, jud in G:
                price = lambda i: 100 * max(0, COST[o["opts"][i - 2][0]] - COST[o["model"][0]]); net = lambda i: see[i][0] - 0.5 * see[i][1]          # half the worth for damage we deal: the model may be attacking
                ok = [i for i in range(2, len(see)) if see[i] is not None and jud[i] is not None]
                if not ok: continue
                b = min(ok, key=lambda i: net(i) + price(i))
                if net(1) - net(b) - price(b) > gain: sw.append((jud[1][0] - jud[b][0], jud[1][1] - jud[b][1], o, b))
            if not sw: continue
            s = [x[0] for x in sw]; per = sum(s) / nm
            print(f"{name:15s} gain > {gain}: plays {len(G) / nm:.1f} a match (undefended {st.mean(r[2][0][0] for r in G):.0f}, model {st.mean(r[2][1][0] for r in G):.0f}) | swaps {len(sw) / nm:.2f} a match | saves {st.mean(s):.0f} each, better {sum(x > 100 for x in s)}, worse {sum(x < -100 for x in s)}"
                  f" | their towers {-st.mean(x[1] for x in sw):+.0f} each | a match: {per:.0f} simulated, {per * EFFECT:.0f} after the live discount = {per * EFFECT / 4361:.1%} of our damage")
            if gain == 300: print("      ", collections.Counter((x[2]["model"][0], x[2]["opts"][x[3] - 2][0]) for x in sw).most_common(8), "| elixir", round(st.mean(COST[x[2]["model"][0]] for x in sw), 1), "->", round(st.mean(COST[x[2]["opts"][x[3] - 2][0]] for x in sw), 1))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
