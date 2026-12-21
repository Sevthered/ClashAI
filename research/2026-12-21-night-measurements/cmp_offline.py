"""Compare two run_offline logs frame by frame: decisions changed, plays, cards, elixir at play, rules, held units."""
import json, sys, collections
def load(p): return {r["frame"]: r for r in map(json.loads, open(p))}
A, B = load(sys.argv[1]), load(sys.argv[2])
k = sorted(set(A) & set(B))
def summ(R, name):
    plays = [R[f] for f in k if R[f]["decision"]["play"]]
    el = [p["reads"]["elixir"] for p in plays if p["reads"].get("elixir") is not None]
    rules = collections.Counter(p["decision"].get("rule", "model") for p in plays)
    cards = collections.Counter(p["decision"]["card"] for p in plays)
    print(f"{name}: plays {len(plays)}/{len(k)}  elixir@play {sum(el)/max(1,len(el)):.2f}  rules {dict(rules)}  cards {dict(cards)}")
summ(A, "A"); summ(B, "B")
same_play = sum(A[f]["decision"]["play"] == B[f]["decision"]["play"] for f in k)
both = [f for f in k if A[f]["decision"]["play"] and B[f]["decision"]["play"]]
same_card = sum(A[f]["decision"]["card"] == B[f]["decision"]["card"] for f in both)
dist = [((A[f]["decision"]["x"]-B[f]["decision"]["x"])*18)**2 + ((A[f]["decision"]["y"]-B[f]["decision"]["y"])*32)**2 for f in both if A[f]["decision"]["card"] == B[f]["decision"]["card"]]
moved = sum(d ** 0.5 > 1.0 for d in dist)
print(f"same play/wait {same_play}/{len(k)}; both play {len(both)}, same card {same_card}, same card moved >1 tile {moved}")
