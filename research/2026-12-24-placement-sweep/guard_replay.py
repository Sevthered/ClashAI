"""Every forced win-condition answer over whole logged matches, old guard v new (auto23-29):  .venv/bin/python guard_replay.py RUN [RUN ...]
Same reads, same model (d256x4, tau 0.65); the logged plays are the history, so each difference is this guard's doing at that read."""
import json
import sys

import torch

torch.set_num_threads(1)
sys.path[:0] = [".", "research/2026-12-22-full-review/scripts/live"]
import lib  # noqa: E402
import pipeline.live.agent as A  # noqa: E402
import pipeline.live.guards as G  # noqa: E402
from pipeline.live.perception import Detection, Perception, Reads  # noqa: E402

key = Perception(A.XBOW30_BAB, threads=1).key_of; HT = dict(G.HOG_TESLA)
out = {"old": [], "new": []}
for name, mem, spots in (("old", 0.0, {}), ("new", 1.3, HT)):
    G.WIN_MEMORY_S = mem; G.HOG_TESLA.clear(); G.HOG_TESLA.update(spots)
    pol = A.LivePolicy("models/gen_sweep_d256x4_s0.pt", tau=.65)
    for run in sys.argv[1:]:
        for m in lib.load(run):
            pol.new_match()
            for r in m["recs"]:
                R, q = r["reads"], r["decision"]
                if R["t_sec"] is None: continue
                us = [Detection(key.get(u[0]), u[1], u[2] / 18, u[3] / 32, u[4], u[0], held=h)
                      for L, h in ((R["units"], False), ([u for u in R.get("held_units", []) if u[1] == 1], True)) for u in L]
                x = Reads(True, R["timer_text"], R["timer_conf"], R["t_sec"], R["elixir"], R["hand"], R["ready"], R["next_card"], R["tower_hp"], us)
                pol.show_own(x)
                near = any(u.side == 1 and u.bab in G.WINCON for u in us) or pol.wincon._prev
                if near or q["play"]:
                    d = pol.decide(x, r["tower_frac"], [f is None or f > 0 for f in r["tower_frac"]], q.get("opp_elixir", 5.8))
                    if d["play"] and d.get("rule") == "wincon":
                        out[name].append((run, m["n"], round(R["t_sec"], 1), d["wincon"][0], d["card"], round(d["x"] * 18, 1), round(32 - d["y"] * 32, 1)))
                        pol.wincon.answered(R["t_sec"], G.WinconThreat(d["wincon"][0], d["wincon"][1], d["wincon"][2], False))
                else:
                    pol.prev_hand = list(R["hand"]); pol.wincon.update(R["t_sec"], us)
                if q["play"] and r.get("accepted"):
                    pol.done.append((q["tick"], q["slot"], q["x"], q["y"])); pol._slot_played(q["hand_pos"], q["card"])
json.dump(out, sys.stdout)
