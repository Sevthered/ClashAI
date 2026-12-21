"""Counterfactual on logged X-Bow decisions: the model's X-Bow cell distribution with the logged board (factual) vs
the dead enemy princess tower set alive. Mass by region: own half dead lane / own half live lane / pocket / other."""
import json, re, numpy as np, torch, collections
from pipeline import obs_contract as OC
from pipeline.live.agent import LivePolicy, XBOW30_BAB, OPP_ELIXIR_PRIOR
from pipeline.live.perception import Perception, Detection, Reads
from pipeline.model_v3 import cell_xy
from pipeline.dataset import _past
pol = LivePolicy("models/gen_sweep_d256x4_s0.pt", tau=0.65)
key_of = Perception(XBOW30_BAB).key_of
slot = pol.slot_of_bab["x_bow"]
def dist(reads, frac, alive, opp):
    bs = pol.board(reads, frac, alive, opp)
    tok, mask, sc = OC.to_tokens(bs, pol.E.MAX_U)
    row = pol.policy.row(tok, mask, sc, _past([], int(round(bs.t_sec * 20))), pol.slot_card, pol.slot_form)
    enc, heads, pp, hand = pol.policy.forward_batch([row], pol.device)
    with torch.no_grad():
        lg = pol.policy.cell_logits(enc, torch.tensor([slot], device=pol.device))[0].float().cpu().numpy()
    p = np.exp(lg - lg.max()); p /= p.sum()
    xy = np.array([cell_xy(c, pol.grid) for c in range(len(p))]) * [18, 32]
    return p, xy
def regions(p, xy, dead_lane):
    left = xy[:, 0] < 9
    lane_dead = left if dead_lane == "L" else ~left
    own = xy[:, 1] >= 15
    return {"own_dead": p[own & lane_dead].sum(), "own_live": p[own & ~lane_dead].sum(), "pocket": p[~own & lane_dead].sum(),
            "enemy_other": p[~own & ~lane_dead].sum()}
agg = collections.defaultdict(list); n = 0; agree = 0
for tag in ("auto23",):
    out = open(f"data/live_logs/{tag}.out").read().splitlines()
    rows = [json.loads(l) for l in open(f"data/live_logs/{tag}.jsonl")]
    bym = {}; m = 1
    for r in rows:
        if r.get("event") == "match_end": m += 1; continue
        if "reads" in r: bym.setdefault(m, []).append(r)
    m = 1
    for line in out:
        if " over " in line: m += 1; continue
        g = re.match(r"t=(\d+) el=(\d+) p=([\d.]+) PLAY x_bow @\(([\d.]+),([\d.]+)\)", line)
        if not g: continue
        t = int(g[1])
        rs = [r for r in bym.get(m, []) if (r.get("decision") or {}).get("play") and abs(r["reads"]["t_sec"] - t) < 1.0]
        if not rs: continue
        r = min(rs, key=lambda r: abs(r["reads"]["t_sec"] - t)); en = r["tower_frac"][3:]
        dead = [l for l, i in (("L", 1), ("R", 2)) if en[i] <= 0]
        if len(dead) != 1: continue
        R = r["reads"]
        units = [Detection(key_of.get(u[0]), u[1], u[2] / 18, u[3] / 32, u[4], u[0]) for u in R["units"]]
        reads = Reads(True, R["timer_text"], R["timer_conf"], R["t_sec"], R["elixir"], R["hand"], R["ready"], R["next_card"], R["tower_hp"], units)
        frac = list(r["tower_frac"]); alive = [f > 0 for f in frac]
        opp = r["decision"].get("opp_elixir", OPP_ELIXIR_PRIOR)
        p, xy = dist(reads, frac, alive, opp)
        top = int(np.argmax(p)); agree += int(abs(xy[top][0] - float(g[4]) * 18) < 1.5 and abs(xy[top][1] - float(g[5]) * 32) < 1.5)
        f2, a2 = list(frac), list(alive); i = 4 if dead[0] == "L" else 5; f2[i], a2[i] = 1.0, True
        p2, _ = dist(reads, f2, a2, opp)
        f3 = list(frac)                                   # king misread fixed (484 -> full)
        if R["tower_hp"][3] == 484: f3[3] = 1.0
        p3, _ = dist(reads, f3, alive, opp)
        for name, pp_ in (("factual", p), ("dead tower set ALIVE", p2), ("king 484 fixed", p3)):
            agg[name].append(regions(pp_, xy, dead[0]))
        n += 1
print(f"{n} X-Bow decisions with exactly one enemy princess down; offline top cell = played cell in {agree}/{n}")
for name, lst in agg.items():
    print(f"{name:22s}", {k: round(float(np.mean([d[k] for d in lst])), 3) for k in lst[0]})
