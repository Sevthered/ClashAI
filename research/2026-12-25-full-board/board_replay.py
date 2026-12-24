"""The finished check (scope board) through the live code on every logged match: decide / options / review / swap with the real simulator process; swaps judged in unseen worlds.

    .venv/bin/python board_replay.py CKPT TAU [RUNS]      e.g. auto27,auto28,auto29,auto30

Reads where the agent really played are decided again (the logged board is what the live agent saw). Judge as in board_check.py: HP shares 0.3-1, bodies moved, one in ten missing, landing +-0.25 s, level +-1."""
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

RUNS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["auto23", "auto24", "auto25", "auto26", "auto27", "auto28", "auto29", "auto30"]
pool = D.SimPool(4); assert pool.start(), pool.error
pol, key = A.LivePolicy(sys.argv[1], tau=float(sys.argv[2])), Perception(A.XBOW30_BAB).key_of; levels, tower = D.read_levels(); out, nm, asked, plays = [], 0, [0], 0
for run in RUNS:
    for m in lib.load(run):
        R = [r for r in m["recs"] if r["reads"]["t_sec"] is not None]
        if len(R) < 100: continue
        nm += 1; keep = []
        def ask(f, t, keep=keep): keep.append(f); return pool.ask(f, t)
        c = D.DefenceCheck(ask, mode="on", scope="board", levels=levels, tower_level=tower); c.new_match(); pol.new_match()
        for i, r in enumerate(R):
            X, q = r["reads"], r["decision"]; fr = r["tower_frac"]; al = [f is None or f > 0 for f in fr]; took = q["play"] and r.get("accepted")
            us = [Detection(key.get(u[0]), u[1], u[2] / 18, u[3] / 32, u[4], u[0], held=h) for L, h in ((X["units"], False), (X.get("held_units", []), True)) for u in L]
            x = Reads(True, X["timer_text"], X["timer_conf"], X["t_sec"], X["elixir"], X["hand"], X["ready"], X["next_card"], X["tower_hp"], us); c.watch(r["t_host"], us, fr, al)
            if took and q.get("rule") not in ("barrel", "threat"):
                pol.prev_hand = list(R[i - 1]["reads"]["hand"]) if i else None; d = pol.decide(x, fr, al, q.get("opp_elixir", 5.8)); keep.clear(); t = time.perf_counter(); opt, rec = c.review(r["t_host"], d, lambda: pol.options(x)); ms = (time.perf_counter() - t) * 1000; plays += d["play"]
                if rec is not None:
                    if opt:
                        d2 = pol.swap(d, x, opt); assert X["hand"][d2["hand_pos"]] == d2["card"] and d["allowed"][d2["slot"]] and all(0 <= v <= 1 for v in d2["tap"])
                    out.append(dict(run=run, match=m["n"], t=X["t_sec"], ms=ms, rec=rec, f0=dict(keep[0][0]) if keep else None, pick=[D.SIM_CARD[opt["card"]], opt["x"], opt["y"]] if opt else None, d=(d["card"], opt["card"] if opt else None)))
                pol._pending = []
            else: pol.board(x, fr, al)
            if took: pol.done.append((q["tick"], q["slot"], q["x"], q["y"])); pol._slot_played(q["hand_pos"], q["card"]); c.played()
F, tag = [], []
for i, o in enumerate(out):
    if not o["pick"] or o["rec"]["attack"] != "board": continue
    rng = random.Random(i)
    for w in range(8):
        foes = [[n, min(max(x + rng.uniform(-1, 1), .6), 17.4), min(max(y + rng.uniform(-1, 1), .6), 31.4), rng.uniform(.3, 1)] for n, x, y, _ in o["f0"]["foes"] if rng.random() > .1]; foes = [[n, x, (14.4 if y < 16 else 17.6) if 14.9 < y < 17.1 else y, s] for n, x, y, s in foes]
        k, lv = max(0, 6 + rng.randint(-5, 5)), 10 + rng.choice((-1, 0, 0, 1))
        for name, p in (("model", o["f0"]["plays"][0][:3]), ("swap", o["pick"])): tag.append((i, name)); F.append(dict(o["f0"], foes=foes, enemy_level=lv, fall=0, plays=[[*p, k]]))
V = collections.defaultdict(list)
for a in range(0, len(F), 2000):
    for (i, n), v in zip(tag[a:a + 2000], pool.ask(F[a:a + 2000], 100)): V[(i, n)].append(v)
pool.close(); ms = sorted(o["ms"] for o in out); fail = collections.Counter(o["rec"]["failed"] for o in out if "failed" in o["rec"]); kinds = collections.Counter("board" if o["rec"]["attack"] == "board" else "lone" for o in out)
print(f"{nm} matches, {plays / nm:.1f} plays a match, reviewed {len(out) / nm:.1f} ({dict(kinds)}) | {ms[len(ms) // 2]:.0f} ms median, {ms[int(len(ms) * .95)]:.0f} p95, {ms[-1]:.0f} max | failed {dict(fail)}")
S = []
for i in sorted({i for i, _ in V}):                              # (a generator inside a list here once scored every swap with the last one's numbers)
    a, b = V[(i, "model")], V[(i, "swap")]
    if None not in a + b: S.append((st.mean(v[0] for v in a) - st.mean(v[0] for v in b), st.mean(v[1] for v in a) - st.mean(v[1] for v in b)))
W = [o for o in out if o["pick"] and o["rec"]["attack"] == "board"]; save = [s[0] for s in S]
print(f"board swaps {len(W) / nm:.2f} a match, same card moved {sum(o['d'][0] == o['d'][1] for o in W) / len(W):.0%} | saves {st.mean(save):.0f} each in unseen worlds, better {sum(s > 100 for s in save)}, worse {sum(s < -100 for s in save)} of {len(save)} | we deal {-st.mean(s[1] for s in S):+.0f}"
      f" | elixir {st.mean(D.COST[o['d'][0]] for o in W):.1f} -> {st.mean(D.COST[o['d'][1]] for o in W):.1f} | a match {sum(save) / nm:.0f} simulated, ~{sum(save) / nm * .33:.0f} live | lone swaps {sum(bool(o['pick']) and o['rec']['attack'] != 'board' for o in out)}")
print("   ", collections.Counter(o["d"] for o in W).most_common(10))
