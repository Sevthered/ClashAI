"""Read defence_check.py's output:  .venv/bin/python defence_report.py data/defence_cands.json data/defence_out.json"""
import collections
import json
import random
import statistics as st
import sys

D, V = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); A = D["attacks"]
COST = {"knight": 3, "archers": 3, "tesla": 4, "x_bow": 6, "skeletons": 1, "electro_spirit": 1, "the_log": 2, "fireball": 4}
see, jud = collections.defaultdict(list), collections.defaultdict(list)
for i, k, w, v in V: (see if w == "see" else jud)[(i, k)].append(v)
S, J = {k: st.mean(v) for k, v in see.items()}, {k: st.mean(v) for k, v in jud.items()}
key = lambda ri, c: f"{ri}|{c['card']}|{c['x']}|{c['y']}"
rows = []
for r in D["rows"]:
    i, rs = r["i"], r["reads"]; m = next((k for k, x in enumerate(rs) if x["model"]), None); first = next((k for k, x in enumerate(rs) if x["cands"]), None)
    if first is None: continue
    best = lambda ri: min((key(ri, c) for c in rs[ri]["cands"]), key=lambda k: S[(i, k)])
    same = lambda ri, card: min((key(ri, c) for c in rs[ri]["cands"] if c["card"] == card), key=lambda k: S[(i, k)], default=None)
    row = dict(i=i, card=A[i]["card"], wait=J[(i, "wait")], early=J[(i, best(first))], early_card=best(first).split("|")[1])
    if m is not None and rs[m]["cands"]:
        mc = rs[m]["model"]["card"]; t = same(m, mc)
        row.update(model=J[(i, "model")], model_card=mc, check=J[(i, best(m))], check_card=best(m).split("|")[1], tile=J[(i, t)] if t else J[(i, "model")],
                   rnd=st.mean(J[(i, key(m, c))] for c in rs[m]["cands"]), oracle=min(J[(i, key(m, c))] for c in rs[m]["cands"]), dt=rs[m]["dt"])
        # only overrule the model when the simulator sees a clear gain
        row["clear"] = J[(i, best(m))] if S[(i, "model")] - S[(i, best(m))] > 300 else row["model"]; row["overruled"] = S[(i, "model")] - S[(i, best(m))] > 300
    rows.append(row)


def ci(d):
    rng = random.Random(0); b = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(4000)); return f"{st.mean(d):+.0f} [{b[100]:+.0f}, {b[3899]:+.0f}]"


P = [r for r in rows if "model" in r]
print(f"{len(rows)} attacks with something to play; the model plays within the first reads in {len(P)}")
for name, G in [("all", P)] + [(c, [r for r in P if r["card"] == c]) for c in ("HogRider", "Princess", "BattleRam", "RoyalHogs")]:
    if len(G) < 5: continue
    g = lambda k: round(st.mean(r[k] for r in G))
    print(f"\n{name} n {len(G)}: nothing {g('wait')} | model {g('model')} | a random one of its candidates {g('rnd')} | check: its card, best tile {g('tile')} | check: card and tile {g('check')} | only when clearly better {g('clear')} ({sum(r['overruled'] for r in G)} overruled) | hindsight best {g('oracle')}")
    for k in ("tile", "check", "clear"): print(f"     {k} - model: {ci([r[k] - r['model'] for r in G])} better in {sum(r[k] < r['model'] - 100 for r in G)}, worse in {sum(r[k] > r['model'] + 100 for r in G)}")
print("\nelixir spent: model", round(st.mean(COST[r["model_card"]] for r in P), 1), "check", round(st.mean(COST[r["check_card"]] for r in P), 1))
print("model picks", collections.Counter(r["model_card"] for r in P).most_common(), "\ncheck picks", collections.Counter(r["check_card"] for r in P).most_common())
print("\nplaying the check's best at the very first read, every attack:", round(st.mean(r["early"] for r in rows)), "| where the model played:", round(st.mean(r["early"] for r in P)), "| where it still waited:", len(rows) - len(P), "attacks", round(st.mean([r["early"] for r in rows if "model" not in r] or [0])))
