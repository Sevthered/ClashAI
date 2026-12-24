"""Best pairs per attack:  python report_pairs.py data/pairs.jsonl data/all_box.jsonl data/all_mac.jsonl"""
import collections
import json
import statistics as st
import sys

single = {}
for p in sys.argv[2:]:
    for line in open(p):
        r = json.loads(line); e, at, k = r["key"]
        if at != "(3, 17)": continue
        d = collections.defaultdict(list)
        for rows in r["rows"].values():
            for x, y, v in rows: d[(x, y)].append(v)
        single.setdefault(e, []).append((min(st.mean(v) for v in d.values() if len(v) == 9), k))
A = collections.defaultdict(list); n = 0
for line in open(sys.argv[1]):
    r = json.loads(line); n += r["sims"]
    if r["best"]: A[r["attack"]].append((r["best"][0], r["cost"]))
print(n, "simulations")
for e, v in A.items():
    v.sort(key=lambda z: (round(z[0][0], -2), z[1])); m, k = min(single[e])
    print(f"\n{e}: one card {m:.0f} ({k}); pairs that stop it (mean <= 100): {sum(z[0][0] <= 100 for z in v)} of 28, cheapest {min((c for z, c in v if z[0] <= 100), default=None)} elixir")
    for (mean, worst, exact, cards, p), c in v[:4]:
        print(f"   {mean:5.0f} (worst {worst}) {c} elixir: {cards[0]} at {p[0]},{p[1]}, then {cards[1]} at {p[2]},{p[3]} after {p[4] / 20:.2f} s")
win = collections.Counter(tuple(sorted(z[0][3])) for v in A.values() for z in v if z[0][0] <= 100)
print("\npairs by attacks stopped:", win.most_common(8))
