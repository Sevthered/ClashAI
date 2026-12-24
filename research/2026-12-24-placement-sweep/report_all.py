"""Best single answer of our deck to every attack:  python report_all.py all_box.jsonl all_mac.jsonl [--all]"""
import collections
import json
import statistics as st
import sys

COST = {"Knight": 3, "Archer": 3, "Tesla": 4, "Xbow": 6, "Skeletons": 1, "ElectroSpirit": 1, "Log": 2, "Fireball": 4}
A = collections.defaultdict(dict); und = {}; n = 0
for p in [a for a in sys.argv[1:] if not a.startswith("--")]:
    for line in open(p):
        r = json.loads(line); e, at, k = r["key"]; d = collections.defaultdict(list)
        for t, rows in r["rows"].items():
            n += len(rows)
            for x, y, v in rows: d[(x, y)].append(v)
        full = [(st.mean(v), max(v), z) for z, v in d.items() if len(v) == len(r["rows"])]
        if not full: continue
        m, w, z = min(full); und[(e, at)] = r["undefended"]
        A[(e, at)][k] = (m, w, z, sum(f[0] <= m + 100 for f in full))
print(n, "simulations;", len(A), "attacks;", sum(len(v) == 8 for v in A.values()), "with all 8 cards")
G = collections.Counter(); win = collections.Counter(); hard = []
for a, v in sorted(A.items()):
    if len(v) < 8: continue
    b = min(v.values())[0]; frac = b / min(und[a], 1500)
    G["stopped (<= 100)" if b <= 100 else "mostly (<= 1/3 of undefended)" if b <= min(und[a], 1500) / 3 else "not stopped"] += 1
    win[min(v, key=lambda k: (round(v[k][0], -2), COST[k]))] += 1
    if b > min(und[a], 1500) / 3 and b > 100: hard.append((round(b), a, min(v, key=lambda k: v[k][0])))
    if "--all" in sys.argv: print(f"{a[0]:20s}{a[1]:8s} nothing {und[a]:5d} | " + "  ".join(f"{k} {v[k][0]:.0f}@{v[k][2][0]},{v[k][2][1]}" for k in sorted(v, key=lambda k: v[k][0])[:3]))
print(dict(G)); print("cheapest best card:", win.most_common()); print("not stopped by any one card:", sorted(hard, reverse=True))
tesla = collections.Counter(v["Tesla"][2] for v in A.values() if "Tesla" in v and v["Tesla"][0] <= 100)
print("Tesla stops", sum(tesla.values()), "attacks; its best tiles:", tesla.most_common(6))
