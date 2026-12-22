"""Policy arms (checkpoint x lead) on the cached reads, teacher-forced: the history each arm sees is the LIVE agent's
accepted plays, so every arm answers the same recorded states. Barrel answers are off in every arm.
usage: replay_arms.py READS_DIR OUT.pkl [workers]"""
import copy, pickle, sys, time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CK = {"d4": "gen_sweep_d256x4_s0", "d6": "gen_d256x6_e12_s0", "ft": "gen_ft_gen_d256x6_e12_s0_s0"}
ARMS = [("d4", 0.5), ("d4", 1.3), ("ft", 0.5), ("ft", 1.3), ("d6", 1.3)]
TAU = 0.65
POL = {}


def work(job):
    import torch
    torch.set_num_threads(1)
    from pipeline.live import agent as A
    from pipeline.live.opp_plays import LiveOppElixir
    f, m, lead = job
    if m not in POL:
        POL[m] = A.LivePolicy(ROOT / f"models/{CK[m]}.pt", tau=TAU)
    pol, opp, clock, out = POL[m], LiveOppElixir(), A.MatchClock(), []
    pol.new_match(); pol.lead_s = lead
    for row in pickle.loads(Path(f).read_bytes()):
        r, log = copy.deepcopy(row["reads"]), row["log"]
        r.t_sec = clock(r.t_sec, row["host"])
        pol.own_fix(r)
        oe = opp.update(r.t_sec, r.units, A.open_lanes(row["frac"], row["alive"]))
        pol.lead(r); pol.coast(r)
        d, L = pol.decide(r, row["frac"], row["alive"], oe), log["decision"]
        out.append(dict(t=r.t_sec, el=r.elixir, hand=list(r.hand), d=d, live=L, acc=bool(log.get("accepted")),
                        live_el=log["reads"]["elixir"]))
        if log.get("accepted"):
            pol.confirm() if d["play"] else None
            pol.done.append((L["tick"], L["slot"], L["x"], L["y"]))
            pol._forget_slot(L["hand_pos"])
    return (Path(f).stem, m, lead), out


if __name__ == "__main__":
    fs = sorted(Path(sys.argv[1]).glob("*.pkl"), key=lambda f: -f.stat().st_size)
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    jobs = [(str(f), m, l) for m, l in ARMS for f in fs]          # grouped by arm: a worker rarely reloads a model
    t0 = time.time()
    with get_context("spawn").Pool(n) as pool:
        res = dict(pool.imap_unordered(work, jobs))
    Path(sys.argv[2]).write_bytes(pickle.dumps(res))
    print(f"{len(res)} arm-matches, {time.time() - t0:.0f}s")
