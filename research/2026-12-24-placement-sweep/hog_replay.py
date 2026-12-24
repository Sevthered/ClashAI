"""A checkpoint on the lone-Hog moments of the live logs: how soon after the first sight does it play, what and where?

    .venv/bin/python hog_replay.py CKPT TAU [CKPT TAU ...]        (repo root; run again on every new checkpoint)

The logged reads are fed through the live LivePolicy.decide from the match start (recorded plays as history). After the Hog appears the logged
play is NOT applied, so every checkpoint sees the same board; reads after the agent's own accepted play are not counted (the board has changed)."""
import json
import statistics as st
import sys

import numpy as np
import torch

torch.set_num_threads(2)
sys.path[:0] = [".", "research/2026-12-22-full-review/scripts/live"]
import lib  # noqa: E402
import pipeline.live.agent as A  # noqa: E402
from pipeline.live.perception import Detection, Perception, Reads  # noqa: E402

ATT = [o for o in json.load(open("data/attacks_study.json")) if o["card"] == "HogRider" and not o["others"] and 16.4 <= o["y"] <= 18.7]
M = {}


def run(ckpt, tau):
    pol = A.LivePolicy(ckpt, tau=tau); key = Perception(A.XBOW30_BAB).key_of; out = []
    for run_, mi in sorted({(o["run"], o["match"]) for o in ATT}):
        if run_ not in M: M[run_] = lib.load(run_)
        todo = {o["t"]: o for o in ATT if (o["run"], o["match"]) == (run_, mi)}; last = max(todo)
        pol.new_match(); cur = None
        for r in M[run_][mi - 1]["recs"]:
            R, q = r["reads"], r["decision"]
            if R["t_sec"] is None: continue
            if cur is None and R["t_sec"] > last: break
            us = [Detection(key.get(u[0]), u[1], u[2] / 18, u[3] / 32, u[4], u[0], held=h)
                  for L, h in ((R["units"], False), ([u for u in R.get("held_units", []) if u[1] == 1], True)) for u in L]
            x = Reads(True, R["timer_text"], R["timer_conf"], R["t_sec"], R["elixir"], R["hand"], R["ready"], R["next_card"], R["tower_hp"], us)
            pol.show_own(x)
            if cur is None and R["t_sec"] in todo: cur = dict(o=todo[R["t_sec"]], t0=r["t_host"], g=[], first=None)
            near = cur is not None or any(0 < t - R["t_sec"] < 1.2 for t in todo)      # prev_hand and hand memory need the reads just before
            if near or (R["elixir"] is not None and False):
                d = pol.decide(x, r["tower_frac"], [f is None or f > 0 for f in r["tower_frac"]], q.get("opp_elixir", 5.8))
                if cur is not None:
                    dt = round(r["t_host"] - cur["t0"], 2); cur["g"].append((dt, round(d["p_gate"], 2)))
                    if d["play"] and cur["first"] is None:
                        cur["first"] = (dt, d.get("card") or next((k for k, s in pol.slot_of_bab.items() if s == d["slot"]), None), d.get("why"), d.get("rule"),
                                        round(d["x"] * 18, 1), round(32 - d["y"] * 32, 1))
                    if cur["first"] or dt > 4 or (q["play"] and r.get("accepted")): out.append(cur); cur = None
            if q["play"] and r.get("accepted"):
                pol.done.append((q["tick"], q["slot"], q["x"], q["y"])); pol._slot_played(q["hand_pos"], q["card"])
        if cur: out.append(cur)
    return out


for ck, tau in zip(sys.argv[1::2], map(float, sys.argv[2::2])):
    O = run(ck, tau); f = [c["first"] for c in O if c["first"]]
    g0 = [max(p for dt, p in c["g"] if dt <= 1.1) for c in O]
    tes = [c for c in O if "tesla" in c["o"]["hand"] and (c["o"]["elixir"] or 0) >= 4]
    print(f"{ck} tau {tau}: attacks {len(O)} | plays within 1.1 s {sum(v[0] <= 1.1 for v in f)} | highest gate in the first 1.1 s: median {np.median(g0):.2f}, >= tau {np.mean(np.array(g0) >= tau):.0%}"
          f" | Tesla in hand and affordable {len(tes)}: plays Tesla within 1.1 s {sum(bool(c['first']) and c['first'][0] <= 1.1 and c['first'][1] == 'tesla' for c in tes)}")
    for c in tes: print("   ", c["o"]["run"], c["o"]["match"], round(c["o"]["t"]), "elixir", c["o"]["elixir"], "gate", c["g"][:5], "->", c["first"])
