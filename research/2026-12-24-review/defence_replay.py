"""The defence check end to end on logged matches: LivePolicy.decide / options / swap + DefenceCheck + the real simulator process, as run_live calls them.

    .venv/bin/python defence_replay.py CKPT TAU [WORKERS]

The logged play is the history; at a lone attack each read is decided afresh until the model plays (or the real agent did: the logged board is another one after that).
Judge: model's play and final play in 8 worlds the check did not see (enemy tile +-1, landing +-0.3 s, enemy level +-1), same simulator, first card only."""
import collections
import json
import random
import statistics as st
import sys
import time

import torch

torch.set_num_threads(2)
sys.path[:0] = [".", "research/2026-12-22-full-review/scripts/live"]
import lib  # noqa: E402
import pipeline.live.agent as A  # noqa: E402
import pipeline.live.defence as D  # noqa: E402
from pipeline.live.perception import Detection, Perception, Reads  # noqa: E402

ckpt, tau, workers = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4
pool = D.SimPool(workers); t = time.time(); assert pool.start(), pool.error; print("simulator ready in", round(time.time() - t, 1), "s")
pol, key = A.LivePolicy(ckpt, tau=tau), Perception(A.XBOW30_BAB).key_of
levels, tower = D.read_levels(); out, wall, seen = [], [], 0
RUNS = ["auto23", "auto24", "auto25", "auto26", "auto27", "auto28", "auto29", "auto30"]
for run in RUNS:
    for m in lib.load(run):
        c = D.DefenceCheck(pool.ask, mode="on", levels=levels, tower_level=tower); c.new_match(); pol.new_match(); judged = None; R = [r for r in m["recs"] if r["reads"]["t_sec"] is not None]
        for r in R:
            X, q = r["reads"], r["decision"]
            us = [Detection(key.get(u[0]), u[1], u[2] / 18, u[3] / 32, u[4], u[0], held=h) for L, h in ((X["units"], False), ([u for u in X.get("held_units", []) if u[1] == 1], True)) for u in L]
            x = Reads(True, X["timer_text"], X["timer_conf"], X["t_sec"], X["elixir"], X["hand"], X["ready"], X["next_card"], X["tower_hp"], us)
            pol.show_own(x); fr = r["tower_frac"]; al = [f is None or f > 0 for f in fr]; c.watch(r["t_host"], x.units, fr, al)
            a = c.attack
            if a is not None and a.t0 == r["t_host"]: seen += 1
            if a is not None and not a.done and a is not judged:
                d = pol.decide(x, fr, al, q.get("opp_elixir", 5.8)); t = time.perf_counter(); opt, rec = c.review(r["t_host"], d, lambda: pol.options(x)); el = (time.perf_counter() - t) * 1000
                if rec is not None:
                    wall.append(el); judged = a; d2 = pol.swap(d, x, opt) if opt else d
                    if opt:                                                   # the swapped play must be one the game would take, booked on the right slot
                        assert X["hand"][d2["hand_pos"]] == d2["card"] and d["allowed"][d2["slot"]] and len(pol._pending) >= 1 and 0 <= d2["tap"][0] <= 1 and 0 <= d2["tap"][1] <= 1
                    out.append(dict(run=run, match=m["n"], t=X["t_sec"], rec=rec, attack=a, dt=r["t_host"] - a.t0, model=(d["card"], d["x"] * 18, 32 - d["y"] * 32),
                                    pick=(rec["pick"][0], opt["x"], opt["y"]) if opt else None, would=tuple(rec["pick"][:3]) if rec.get("would_swap") else None))
                pol._pending = []
            else:
                pol.prev_hand = list(X["hand"])
                pol.board(x, fr, al)
            if q["play"] and r.get("accepted"):
                pol.done.append((q["tick"], q["slot"], q["x"], q["y"])); pol._slot_played(q["hand_pos"], q["card"]); c.played()
F, tag = [], []
for i, o in enumerate(out):
    a = o["attack"]; rng = random.Random(i)
    for w in range(8):
        ax = min(max(a.at[0] + rng.choice((-1, 0, 0, 1)), 1.5), 16.5); lv = a.level + rng.choice((-1, 0, 0, 1)); k = round((o["dt"] + D.LAG_S) * 20) + rng.randint(-6, 6)
        for name, p in (("model", o["model"]), ("swap", o["would"]), ("none", None)):
            if name == "swap" and p is None: continue
            tag.append((i, name)); F.append(dict(enemy=a.card, at=[ax, 17.5], enemy_level=lv, levels=levels, tower_level=tower, tower_hp=a.tower_hp, own=a.own, plays=[[D.SIM_CARD[p[0]], p[1], p[2], k]] if p else []))
V = collections.defaultdict(list)
for (i, n), v in zip(tag, pool.ask(F, 120)): V[(i, n)].append(v)
pool.close()
s = sorted(wall); print(f"{seen} lone attacks seen, {len(out)} reviewed; check takes median {s[len(s) // 2]:.0f} ms, p95 {s[int(len(s) * .95)]:.0f}, max {s[-1]:.0f}; no answer in time {sum('failed' in o['rec'] for o in out)}")
mean = lambda i, n: st.mean(V[(i, n)])
for name, I in (("TESTED (acts)", [i for i, o in enumerate(out) if o["rec"]["tested"]]), ("only logged", [i for i, o in enumerate(out) if not o["rec"]["tested"]])):
    W = [i for i in I if out[i]["would"]]; fin = lambda i: mean(i, "swap") if out[i]["would"] else mean(i, "model")
    if not I: continue
    b = sorted(st.mean(random.Random(k).choices([fin(i) - mean(i, "model") for i in I], k=len(I))) for k in range(2000))
    print(f"\n{name}: {len(I)} answers | nothing {st.mean(mean(i, 'none') for i in I):.0f} | model {st.mean(mean(i, 'model') for i in I):.0f} | with the check {st.mean(fin(i) for i in I):.0f} (change [{b[50]:.0f}, {b[1949]:.0f}]) | swaps {len(W)}:"
          f" better {sum(mean(i, 'swap') < mean(i, 'model') - 100 for i in W)}, worse {sum(mean(i, 'swap') > mean(i, 'model') + 100 for i in W)}")
    cost = {k: v for k, v in A.COSTS.items()}
    if W: print("   swaps:", collections.Counter((out[i]["model"][0], out[i]["would"][0]) for i in W).most_common(8), "| elixir", round(st.mean(cost[out[i]["model"][0]] for i in W), 1), "->", round(st.mean(cost[out[i]["would"][0]] for i in W), 1))
for o in [o for o in out if o["would"] and o["rec"]["tested"]][:14]: print("  ", o["run"], o["match"], round(o["t"]), o["rec"]["attack"], "column", o["attack"].at[0], "dt", round(o["dt"], 1), o["rec"]["model"], "->", o["rec"]["pick"], o["rec"]["ms"], "ms")
