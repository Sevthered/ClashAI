"""Does a generalist checkpoint understand the board? Held-out rows with one thing changed, run on every checkpoint.

    python -m pipeline.behaviour_tests --ckpt models/gen_d256x6_e12_s0.pt --data data/gen/xbow30_ft_ws80.npz [--out x.json]

Validation scores reward copying the training boards; these ask what the model does (review 2026-12-22: the live d256x4 put
its pocket plays on the STANDING tower's side in 25 of 78 rows, which no score showed). Each test prints a number, and the
ones with a clear right answer a pass mark (LIMITS):

pocket     human pocket plays with ONE enemy princess down: the model's top cell in the enemy half is on the dead side
swap       the same rows with the enemy princesses' states exchanged: the top cell in the enemy half changes side
mirror     the board turned left-right: same gate (mean |difference|), same card, the mirrored cell within 1.5 tiles
elixir     my elixir swept 3..10 on wait rows: the mean gate per level never falls by more than 0.02
dead_lane  siege / bridge cards on my half with one enemy princess down: share of the model's top cells in the dead lane,
           beside the humans' share on the same rows
quiet      rows with 6+ elixir and no enemy unit past the river: mean gate beside the share of play rows
noise      the same rows with the live reader's errors (live_aug): gate flips at 0.5 and changed cards
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

RIVER, POCKET_Y = 15 / 32, 14.5 / 32
SPELLS = {"fireball", "the-log", "arrows", "zap", "rocket", "lightning", "poison", "freeze", "giant-snowball", "barbarian-barrel",
          "earthquake", "tornado", "rage", "clone", "void", "goblin-barrel", "graveyard", "miner", "goblin-drill", "royal-delivery",
          "goblin-curse", "mirror", "vines"}
LANE_CARDS = ("x-bow", "mortar", "hog-rider", "battle-ram", "ram-rider", "bandit", "royal-hogs")
E_HP, E_ALIVE, M_HP, M_ALIVE = (56, 57), (68, 69), (53, 54), (65, 66)     # sc columns: enemy / my princess L, R
LIMITS = {"pocket_wrong": (0.05, "max"), "swap_moved": (0.85, "min"), "mirror_gate": (0.05, "max"),
          "elixir_drop": (0.02, "max")}


def run(model, b: dict) -> dict:
    with torch.no_grad():
        o = model(b, card=b["card"], form=b["form"])
    cell = o["cell"].float()
    return {"gate": torch.sigmoid(o["gate"].float()).cpu().numpy(), "card": o["card"].float().argmax(-1).cpu().numpy(),
            "cell": cell.cpu().numpy()}


def batched(model, rows, ids, change=None, bs: int = 256) -> dict:
    out = []
    for s in range(0, len(ids), bs):
        b = rows.batch(ids[s:s + bs])
        out.append(run(model, change(b) if change else b))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]} if out else {"gate": np.zeros(0), "card": np.zeros(0),
                                                                              "cell": np.zeros((0, 1))}


def swap_enemy(b: dict) -> dict:
    sc = b["sc"].clone()
    for a, c in (E_HP, E_ALIVE):
        sc[:, [a, c]] = b["sc"][:, [c, a]]
    return dict(b, sc=sc)


def mirrored(b: dict) -> dict:
    from .model_gen import mirror_gen
    tok, sc, past, xy = mirror_gen(b["tok"], b["sc"], b["past"], b["xy"])
    return dict(b, tok=tok, sc=sc, past=past, xy=xy)


def tests(model, arrs: dict, meta: dict, *, n: int = 1500, grid: str = "floor", device: str = "cpu") -> dict:
    from .eval_gen import GenRows
    from .live_aug import live_batch
    from .model_v3 import cell_xy
    V = meta["card_vocab"]
    rng = np.random.default_rng(0)
    val = np.where(arrs["split"] == 1)[0]
    rows = GenRows(arrs, val, torch.device(device))
    pick = lambda m: np.sort(rng.choice(m, min(n, len(m)), replace=False)) if len(m) else m
    sc, play, xy = arrs["sc"][val], arrs["y_gate"][val] == 1, arrs["y_xy"][val]
    dead = sc[:, list(E_ALIVE)] <= 0.5
    one = dead.sum(1) == 1
    side = lambda x: (x >= 0.5).astype(int)
    named = lambda cs: np.isin(arrs["y_card"][val], [V.index(c) for c in cs if c in V])
    cells = None
    r: dict = {"rows": int(len(val))}

    def top(cell, where=None):
        nonlocal cells
        if cells is None:
            cells = np.array([cell_xy(k, grid) for k in range(cell.shape[1])])
        c = cell if where is None else np.where(where(cells)[None], cell, -np.inf)
        return cells[c.argmax(1)]
    far = lambda c: c[:, 1] < RIVER
    # --- pocket / swap
    m = pick(val[play & one & (xy[:, 1] < POCKET_Y) & ~named(SPELLS)])
    if len(m):
        lane = (arrs["sc"][m][:, E_ALIVE[1]] <= 0.5).astype(int)            # 1: the right one is down
        o, w = batched(model, rows, m), batched(model, rows, m, swap_enemy)
        own_choice = top(o["cell"])[:, 1] < RIVER
        wrong = side(top(o["cell"])[:, 0]) != lane
        r.update(pocket_n=int(len(m)), pocket_chosen=float(own_choice.mean()),
                 pocket_wrong=float((wrong & own_choice).sum() / max(1, own_choice.sum())),
                 swap_moved=float((side(top(w["cell"], far)[:, 0]) != lane).mean()))
    # --- dead lane
    m = pick(val[play & one & (xy[:, 1] >= RIVER) & named(LANE_CARDS)])
    if len(m):
        lane = (arrs["sc"][m][:, E_ALIVE[1]] <= 0.5).astype(int)
        t = top(batched(model, rows, m)["cell"])
        r.update(dead_lane_n=int(len(m)), dead_lane_model=float(((side(t[:, 0]) == lane) & (t[:, 1] >= RIVER)).mean()),
                 dead_lane_human=float((side(arrs["y_xy"][m][:, 0]) == lane).mean()))
    # --- mirror
    m = pick(val[play])
    o, w = batched(model, rows, m), batched(model, rows, m, mirrored)
    a, b_ = top(o["cell"]), top(w["cell"])
    r.update(mirror_gate=float(np.abs(o["gate"] - w["gate"]).mean()), mirror_card_same=float((o["card"] == w["card"]).mean()),
             mirror_cell_same=float((np.hypot((a[:, 0] - (1 - b_[:, 0])) * 18, (a[:, 1] - b_[:, 1]) * 32) <= 1.5).mean()))
    # --- elixir
    m = pick(val[~play])
    curve = []
    for e in range(3, 11):
        def at(b, e=e):
            s = b["sc"].clone()
            s[:, 3] = min(10.0, e + 0.5) / 10
            return dict(b, sc=s)
        curve.append(float(batched(model, rows, m, at)["gate"].mean()))
    r.update(elixir_curve=[round(v, 3) for v in curve], elixir_drop=float(max(0.0, max(a - b for a, b in zip(curve, curve[1:])))))
    # --- quiet board
    off, tok = arrs["off"], arrs["tok"]
    cand = pick(val[(sc[:, 3] >= 0.6)])
    calm = np.array([not np.any((tok[off[i]:off[i + 1], 2] > 0.5) & (tok[off[i]:off[i + 1], 5] > 13 / 32)) for i in cand], bool)
    m = cand[calm]
    if len(m):
        r.update(quiet_n=int(len(m)), quiet_gate=float(batched(model, rows, m)["gate"].mean()),
                 quiet_play_rows=float((arrs["y_gate"][m] == 1).mean()))
    # --- the live reader's errors
    m = pick(val)
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    o, w = batched(model, rows, m), batched(model, rows, m, lambda b: live_batch(b, gen))
    r.update(noise_gate_flips=float(((o["gate"] > 0.5) != (w["gate"] > 0.5)).mean()),
             noise_card_changes=float((o["card"] != w["card"]).mean()))
    r["failed"] = [k for k, (lim, kind) in LIMITS.items() if k in r and (r[k] > lim if kind == "max" else r[k] < lim)]
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, nargs="+", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1500, help="rows per test at most")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    from .dataset import load
    from .model_gen import load_model
    arrs, meta = load(a.data)
    res = {}
    for c in a.ckpt:
        model, st = load_model(c, torch.device(a.device))
        if list(st["card_vocab"]) != list(meta["card_vocab"]):
            raise SystemExit(f"{c}: its card ids are not the dataset's")
        model.eval()
        res[c.name] = tests(model, arrs, meta, n=a.n, grid=str(st["args"].get("grid", "floor")), device=a.device)
        print(c.name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[c.name].items()}), flush=True)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    return 1 if any(v["failed"] for v in res.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
