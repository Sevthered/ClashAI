"""The shipped module on the cached reads: background table (--write, from auto23), names, units that get worse, and the
opponent deck tracker with and without it. usage: module_check.py SCORES [--write]"""
import sys
from namer import *
from pipeline.live import names as N
from pipeline.live.opp_plays import LiveOppElixir
from pipeline.live.perception import Detection, UNIT_ALIASES
if "--write" in sys.argv:
    nms, M = load(sys.argv[1], "23"); N.BACKGROUND.write_text(json.dumps({u: round(float(v), 5) for u, v in zip(nms, background(M))}, indent=0) + "\n")
base = json.loads(N.FREQ.read_text())
for run in ("23", "24"):
    nms, M = load(sys.argv[1], run); k = Counter(); per = {}; D = {0: [], 1: []}; gb = {0: [0, 0], 1: [0, 0]}
    for m, z in M.items():
        fq = dict(opponents=base["opponents"] - 1, cards={c: v - (nm(c) in z["deck"]) for c, v in base["cards"].items()})      # without this opponent
        nr = N.EnemyNamer(nms[:z["n"]], {u: u for u in nms}, fq); opp = {0: LiveOppElixir(), 1: LiveOppElixir()}
        for r, T in zip(z["rows"], z["T"]):
            raw = [Detection(d[0], 1, d[2] / 18, d[3] / 32, d[4], d[0], scores=d[6]) for d in r["e"]]; opp[0].update(r["t"], raw)
            fix = [Detection(d[0], 1, d[2] / 18, d[3] / 32, d[4], d[0], scores=d[6]) for d in r["e"]]; nr.update(r["host"], fix); opp[1].update(r["t"], fix)
            for a, b, t in zip(raw, fix, T):
                if t < 0: continue
                t = nms[t]; k["n"] += 1; k["old"] += a.bab == t; k["new"] += b.bab == t; k["brk"] += a.bab == t != b.bab
                q = per.setdefault(t, [0, 0, 0]); q[0] += 1; q[1] += a.bab == t; q[2] += b.bab == t
        for v in (0, 1):
            got = [nm(c) for c in opp[v].cycle.deck]; D[v].append((len(set(got) & set(z["deck"])), len(got)))
            if "goblinbarrel" in z["deck"]: gb[v][1] += 1; gb[v][0] += "goblinbarrel" in got
    print(f"auto{run}: right names {k['old'] / k['n']:.3f} -> {k['new'] / k['n']:.3f}, broken {k['brk'] / k['n']:.3f}")
    print("  units >= 15 graded that got worse:", {u: f"{a / n:.2f}>{b / n:.2f} (n {n})" for u, (n, a, b) in per.items() if n >= 15 and b < a})
    for v, s in ((0, "now"), (1, "name fix")): print(f"  tracked deck, {s}: right cards {np.mean([a for a, _ in D[v]]):.2f} of {np.mean([b for _, b in D[v]]):.2f} listed; Goblin Barrel found {gb[v][0]}/{gb[v][1]}")
