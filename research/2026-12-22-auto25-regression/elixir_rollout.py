"""(1) live a24 vs a25 per match, permutation test; (2) elixir-only rollout: each arm's play rate and spend at each
elixir (from the teacher-forced replay) run forward, to see whether its low-elixir habit compounds. The rollout knows
no board and no hand. usage: elixir_rollout.py OUT.pkl [OUT2.pkl ...]"""
import pickle, sys
import numpy as np
res = {}
for p in sys.argv[1:]: res.update(pickle.loads(open(p, "rb").read()))
COST = dict(tesla=4, x_bow=6, archers=3, knight=3, skeletons=1, electro_spirit=1, the_log=2, fireball=4)
rng = np.random.default_rng(0)
ms = sorted({k[0] for k in res}); A = [m for m in ms if m[:3] == "a24"]; B = [m for m in ms if m[:3] == "a25"]
def live(m):
    r = res[(m, "ft", 1.3)]; pl = [x for x in r if x["acc"]]
    known = [x for x in r if x["el"] is not None and None not in x["hand"]]
    return [sum(x["live"].get("card") == "x_bow" for x in pl), np.mean([x["live_el"] for x in pl if x["live_el"] is not None]),
            np.mean([x["el"] >= 6 for x in known]), np.mean(["x_bow" in x["hand"] for x in known]),
            np.mean(["x_bow" in x["hand"] and x["el"] >= 6 for x in known]), len(pl)]
LA, LB = np.array([live(m) for m in A]), np.array([live(m) for m in B])
print("live            a24    a25    diff   perm p (two-sided)")
for j, n in enumerate(["X-Bows/match", "elixir@play", "time el>=6", "time X-Bow in hand", "in hand & el>=6", "plays/match"]):
    v = np.r_[LA[:, j], LB[:, j]]; d = LB[:, j].mean() - LA[:, j].mean()
    perm = np.array([(lambda q: q[len(A):].mean() - q[:len(A)].mean())(rng.permutation(v)) for _ in range(20000)])
    print(f"{n:19s} {LA[:, j].mean():.2f}  {LB[:, j].mean():.2f}  {d:+.2f}  {(abs(perm) >= abs(d) - 1e-9).mean():.3f}")
def table(arm, mm):
    n, k, spend = np.zeros(11), np.zeros(11), [[] for _ in range(11)]
    for m in mm:
        for x in res[(m, *arm)]:
            if x["el"] is None: continue
            n[x["el"]] += 1
            if x["d"]["play"]: k[x["el"]] += 1; spend[x["el"]].append(COST[x["d"]["card"]])
    return k / np.maximum(n, 1), spend
def roll(arm, mm, N=400):
    h, sp = table(arm, mm); e = np.full(N, 7.0); at, hi = [], []
    for i in range(360):                                   # 180 s at 0.5 s; double elixir from 120 s
        e = np.minimum(10, e + 0.5 / (2.8 if i < 240 else 1.4)); b = e.astype(int); hi.append((b >= 6).mean())
        for j in np.nonzero(rng.random(N) < h[b])[0]:
            if sp[b[j]]: at.append(b[j]); e[j] = max(0, e[j] - rng.choice(sp[b[j]]))
    return np.mean(at), np.mean(hi)
print("\nelixir-only rollout (hazards from all 16 matches): elixir@play, share of time el>=6")
for a in [("d4", .5), ("d4", 1.3), ("d6", 1.3), ("ft", 1.3)]: print(a, "%.2f  %.2f" % roll(a, ms, 2000))
D = []
for _ in range(150):
    bs = list(rng.choice(ms, len(ms))); x, y = roll(("ft", 1.3), bs, 150), roll(("d4", 1.3), bs, 150); D.append(np.subtract(x, y))
D = np.array(D); print("ft - d4 (bootstrap over matches): elixir@play %+.2f [%.2f,%.2f]  el>=6 %+.3f [%.3f,%.3f]" % (D[:,0].mean(), *np.percentile(D[:,0],[2.5,97.5]), D[:,1].mean(), *np.percentile(D[:,1],[2.5,97.5])))
