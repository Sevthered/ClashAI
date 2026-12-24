"""Numbers for the README from study.py's two outputs:  .venv/bin/python report.py data/table.json data/real.json"""
import collections
import json
import statistics as st
import sys

T, R = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
D = collections.defaultdict(dict)                                    # (enemy spot, card) -> (tile, tick) -> damage
for (e, x, y, k, t), out in T["rows"]:
    for a, b, d in out: D[(f"{e}@{x},{y}", k)][(a, b, t)] = d
print("== TABLE: mean damage over landings 1.8-3.0 s (= a reply decided 0-1.2 s after the attack is seen), best tile; worst landing; as good; latest")
for spot, base in T["base"].items():
    print(f"\n{spot}  undefended {base}")
    for k in ("Tesla", "Xbow", "Knight", "Archer", "Skeletons", "ElectroSpirit", "Log", "Fireball"):
        d = D[(spot, k)]; ts = sorted({t for *_, t in d}); early = [t for t in ts if 36 <= t <= 60]
        tl = {(a, b) for a, b, _ in d}
        sc = sorted((st.mean(d[(*z, t)] for t in early), max(d[(*z, t)] for t in early), z) for z in tl if all((*z, t) in d for t in early))
        m, w, z = sc[0]; near = [s for s in sc if s[0] <= m + 100]
        late = max((t for t in ts if min(d.get((*q, t), 9e9) for q in tl) <= m + 100), default=None)
        print(f"  {k:14s} {m:6.0f} worst {w:5d} tile {z}  tiles within 100: {len(near):3d} {[s[2] for s in near[:8]]}  still possible landing at {late / 20:.2f} s")

A = R["attacks"]; F = {}; B = collections.defaultdict(list)
for i, (w, _), r in R["rows"]:
    if r is None: continue
    if w == "fixed": F[i] = r
    else: B[i].append((r["best"][0], r["card"], r["best"][1], r["n_as_good"]))
mean = lambda v: sum(v) / len(v)
print("\n== REAL GAME CHECK: simulated damage with the agent's replies v the damage read live in the next 12 s (princess towers, max HP 2534)")
pairs = []
for i, o in enumerate(A):
    r = F[i]
    if o["mixed"] or any(v is None for v in o["lost"]) or o["span"] < 9: continue
    pairs.append((o["card"], o["run"], o["match"], o["t"], r["n_plays"], r["none"], round(r["actual"][1] if r["actual"] else r["none"]),
                  round((max(0, o["lost"][1]) + max(0, o["lost"][2])) * 2534 + max(0, o["lost"][0]) * 4824), o["frac0"][1:]))
for p in pairs: print("  ", *p)
if len(pairs) > 2:
    x, y = [p[6] for p in pairs], [p[7] for p in pairs]
    rk = lambda v: [sorted(v).index(a) + (v.count(a) - 1) / 2 for a in v]
    print("n", len(pairs), "mean sim", round(mean(x)), "mean live", round(mean(y)), "| Pearson %.2f Spearman %.2f" % (st.correlation(x, y), st.correlation(rk(x), rk(y))),
          "| within 350:", sum(abs(a - b) <= 350 for a, b in zip(x, y)), "| hurt / not agree:", sum((a > 100) == (b > 100) for a, b in zip(x, y)))
print("\n== AGENT v BEST TILE (simulated, all lone bridge attacks)")
for card in ("HogRider", "Princess", "BattleRam", "RoyalHogs", "all"):
    I = [i for i, o in enumerate(A) if (card in ("all", o["card"])) and F[i]["actual"] and B[i]]
    if not I: print(card, 0); continue
    first = [(mean(F[i]["first"]), next((b[0] for b in B[i] if b[1] == F[i]["first_card"]), None)) for i in I]
    first = [f for f in first if f[1] is not None]
    print(f"{card:10s} n {len(I):3d} | nothing {mean([F[i]['none'] for i in I]):5.0f} | agent, all its cards {mean([mean(F[i]['actual']) for i in I]):5.0f} (elixir {mean([F[i]['cost'] for i in I]):.1f})"
          f" | first card, its tile {mean([f[0] for f in first]):5.0f} -> same card, best tile {mean([f[1] for f in first]):5.0f} | best single card in hand {mean([min(B[i])[0] for i in I]):5.0f}"
          f" | no answer: {sum(1 for j, o in enumerate(A) if card in ('all', o['card']) and not F[j]['actual'])}")
print("\nfirst card -> (n, its tile, best tile)")
G = collections.defaultdict(list)
for i, o in enumerate(A):
    b = next((b for b in B[i] if b[1] == F[i]["first_card"]), None)
    if b: G[(o["card"], F[i]["first_card"])].append((mean(F[i]["first"]), b[0], F[i]["first_xy"], b[2], F[i]["none"], o))
for k, v in sorted(G.items(), key=lambda kv: -len(kv[1])):
    print(k, len(v), round(mean([a[0] for a in v])), round(mean([a[1] for a in v])), "| useless (>= 90% of nothing):", sum(a[0] >= .9 * a[4] for a in v))
print("\nbest card in hand:", collections.Counter(min(b)[1] for i, b in B.items()).most_common())
