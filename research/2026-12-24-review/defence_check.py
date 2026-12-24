"""Would a simulator check on the model's own top defensive choices have done better? The 77 lone bridge attacks of the live logs (attacks.py).

    1. .venv/bin/python defence_check.py candidates CKPT TAU data/defence_cands.json        the model's choices at the first four reads of each attack
    2. ROYALE_RUNTIME=unpinned-linux SIMPYTHON defence_check.py simulate data/defence_cands.json data/defence_out.json

A candidate = one of the model's TOP_CARDS affordable cards on one of that card's TOP_CELLS best cells (at least 1.5 tiles apart). The chooser simulates from what the reader
saw; the judge is the same simulator with the world it did NOT see: enemy tile off by up to one, landing up to 0.3 s off, enemy level one up or down. Choosing and judging on
the same runs would only show that a minimum is small."""
import json
import random
import statistics as st
import sys

TOP_CARDS, TOP_CELLS, READS = 4, 4, 4


def candidates(ckpt, tau, out):
    sys.path[:0] = [".", "research/2026-12-22-full-review/scripts/live"]
    import lib
    import numpy as np
    import torch
    torch.set_num_threads(4)
    import pipeline.live.agent as A
    from pipeline.dataset import _past
    from pipeline.live.perception import Detection, Perception, Reads
    from pipeline.model_v3 import cell_xy
    from pipeline import obs_contract as OC
    ATT = json.load(open("data/real_final.json"))["attacks"]
    pol = A.LivePolicy(ckpt, tau=float(tau)); key = Perception(A.XBOW30_BAB).key_of; card_of = {s: k for k, s in pol.slot_of_bab.items()}; M, rows = {}, []
    for ai, o in enumerate(ATT):
        M.setdefault(o["run"], None)
        if M[o["run"]] is None: M[o["run"]] = lib.load(o["run"])
        R = [r for r in M[o["run"]][o["match"] - 1]["recs"] if r["reads"]["t_sec"] is not None]
        i0 = next(i for i, r in enumerate(R) if r["reads"]["t_sec"] == o["t"]); t0 = R[i0]["t_host"]
        pol.new_match(); reads = []
        for i, r in enumerate(R[: i0 + READS]):
            q, X = r["decision"], r["reads"]
            if i >= i0 - 3:
                us = [Detection(key.get(u[0]), u[1], u[2] / 18, u[3] / 32, u[4], u[0], held=h)
                      for L, h in ((X["units"], False), ([u for u in X.get("held_units", []) if u[1] == 1], True)) for u in L]
                x = Reads(True, X["timer_text"], X["timer_conf"], X["t_sec"], X["elixir"], X["hand"], X["ready"], X["next_card"], X["tower_hp"], us)
                pol.show_own(x); fr = r["tower_frac"]; al = [f is None or f > 0 for f in fr]
                d = pol.decide(x, fr, al, q.get("opp_elixir", 5.8))
                if i >= i0:
                    bs = pol.board(x, fr, al, q.get("opp_elixir", 5.8)); tok, mask, sc = OC.to_tokens(bs, pol.E.MAX_U)
                    row = pol.policy.row(tok, mask, sc, _past(pol.done, int(round(bs.t_sec * 20))), pol.slot_card, pol.slot_form)
                    enc, heads, pp, _ = pol.policy.forward_batch([row], pol.device); lg = heads["card"][0].float().cpu().numpy(); ok = np.array(d["allowed"], bool); c = []
                    for s in [s for s in np.argsort(-np.where(ok, lg, -np.inf)) if ok[s]][:TOP_CARDS]:
                        with torch.no_grad(): cl = pol.policy.cell_logits(enc, torch.tensor([int(s)], device=pol.device))[0].float().cpu().numpy()
                        got = []
                        for ce in np.argsort(-cl)[:400]:
                            px, py = A.snap_tap(card_of[int(s)], *cell_xy(int(ce), pol.grid)); p = (px * 18, 32 - py * 32)
                            if all(max(abs(p[0] - g[0]), abs(p[1] - g[1])) >= 1.5 for g in got): got.append(p)
                            if len(got) == TOP_CELLS: break
                        c += [dict(card=card_of[int(s)], x=round(float(p[0]), 2), y=round(float(p[1]), 2), rank=k) for k, p in enumerate(got)]
                    e = [u for u in X["units"] if u[1] == 1]
                    reads.append(dict(dt=round(r["t_host"] - t0, 2), p=round(float(pp[0]), 3), elixir=X["elixir"], cands=c, model=dict(card=d["card"], x=round(d["x"] * 18, 2), y=round(32 - d["y"] * 32, 2), why=d.get("rule") or "model") if d["play"] else None))
                    if q["play"] and r.get("accepted"): break                         # after our real play the logged board is another one
            if q["play"] and r.get("accepted"):
                pol.done.append((q["tick"], q["slot"], q["x"], q["y"])); pol._slot_played(q["hand_pos"], q["card"])
        rows.append(dict(i=ai, reads=reads))
    json.dump(dict(attacks=ATT, rows=rows, ckpt=ckpt), open(out, "w"))
    print(len(rows), "attacks;", st.mean(len(r["reads"]) for r in rows), "reads each;", st.mean(len(x["cands"]) for r in rows for x in r["reads"]), "candidates a read")


def world(o, rng=None):
    """(enemy tile, level shift, landing shift in ticks); the seen one, or one the reader could have got wrong."""
    x = min(max(int(o["x"] if o["x"] <= 9 else 18 - o["x"]), 1), 16)
    if rng is None: return (x, 17), 0, 0
    return (min(max(x + rng.choice((-1, 0, 0, 1)), 1), 8), 17), rng.choice((-1, 0, 0, 1)), rng.randint(-6, 6)


def sim(j):
    import fast as F
    import study as T
    from pipeline import royale_runtime
    royale_runtime.activate()
    import royalegym.rust_engine as RE
    if not hasattr(RE, "_one"):                                      # one engine a process: every run resets it, building one takes far longer than a run
        RE._one = RE.RustEngine(); RE.RustEngine = lambda: RE._one
    o, plays, (at, lv, dt) = j                                       # plays: [(card, x, y, decision seconds)] in the left-lane frame
    T.ELV[o["card"]] = {"HogRider": 11}.get(o["card"], 10) + lv
    sp = tuple((T.BODY[n], round(min(max(18 - x if o["x"] > 9 else x, .6), 17.4), 1), round(min(max(y, .6), 31), 1)) for n, x, y in o["own"] if n in T.BODY)
    cards = [T.LIVE[p[0]] for p in plays] or ["Knight"]
    f = F.Fast(o["card"], at, cards, sp); f.begin(0); now = 0
    for s, (c, x, y, t) in enumerate(plays):
        k = max(now, round((t + T.LAG_S) * 20) + dt); f.b.step([], k - now); now = k
        f.play(s, int((18 - x if o["x"] > 9 else x) * T.S), int(y * T.S))
    return f.finish()


def simulate(inp, out):
    import multiprocessing as mp
    import os
    sys.path.insert(0, __file__.replace("2026-12-24-review/defence_check.py", "2026-12-24-placement-sweep"))
    os.nice(5); D = json.load(open(inp)); A = D["attacks"]; jobs, tag = [], []
    def add(t, o, plays, w): tag.append(t); jobs.append((o, plays, w))
    for r in D["rows"]:
        o, rs = A[r["i"]], r["reads"]; rng = random.Random(r["i"]); W = [world(o, rng) for _ in range(8)]
        opts = {"wait": []}
        for ri, x in enumerate(rs):
            for c in x["cands"]: opts[f"{ri}|{c['card']}|{c['x']}|{c['y']}"] = [(c["card"], c["x"], c["y"], x["dt"])]
            if x["model"] and "model" not in opts: m = x["model"]; opts["model"] = [(m["card"], m["x"], m["y"], x["dt"])]
        for k, p in opts.items():
            for q in ((0, 0), (0, -5), (0, 5)): add((r["i"], k, "see"), o, p, (world(o)[0], 0, q[1]))
            for w in W: add((r["i"], k, "judge"), o, p, w)
    print(len(jobs), "simulations", flush=True)
    with mp.Pool(8) as p: v = p.map(sim, jobs, chunksize=16)
    json.dump([[*t, x] for t, x in zip(tag, v)], open(out, "w"))


if __name__ == "__main__":
    {"candidates": candidates, "simulate": simulate}[sys.argv[1]](*sys.argv[2:])
