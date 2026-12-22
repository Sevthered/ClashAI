"""Tables from replay_arms.py output. usage: summarise.py OUT.pkl [OUT2.pkl ...]"""
import pickle, sys
import numpy as np
res = {}
for p in sys.argv[1:]:
    res.update(pickle.loads(open(p, "rb").read()))
XB = "x_bow"
rng = np.random.default_rng(0)
arms = sorted({k[1:] for k in res})
runs = {"a24": sorted({k[0] for k in res if k[0][:3] == "a24"}), "a25": sorted({k[0] for k in res if k[0][:3] == "a25"})}


def stat(rows):
    act = [x for x in rows if any(x["d"]["allowed"])]
    pl = [x for x in rows if x["d"]["play"]]
    xa = [x for x in rows if x["hand"].count(XB) and (x["el"] or 0) >= 6 and x["d"].get("rule") is None]
    eps, inside = [], False                       # runs of reads with an X-Bow in hand: did the arm ever choose it?
    for x in rows:
        h = XB in x["hand"]
        if h and not inside: eps.append(False)
        inside = h if (h or None not in x["hand"]) else inside
        if inside and x["d"]["play"] and x["d"].get("card") == XB: eps[-1] = True
    low = [x for x in act if x["el"] is not None and x["el"] <= 5]
    mean = lambda v: float(np.mean(v)) if len(v) else np.nan
    return dict(play=mean([x["d"]["play"] for x in act]), low=mean([x["d"]["play"] for x in low]),
                el=mean([x["el"] for x in pl if x["el"] is not None]),
                xb6=mean([x["d"]["play"] and x["d"].get("card") == XB for x in xa]), ep=mean(eps), n_ep=len(eps),
                agree=mean([x["d"]["play"] == x["live"]["play"] for x in rows]))


for run, ms in runs.items():
    print(f"\n== {run} ({len(ms)} matches)  mean over matches\narm        play|act  play|el<=5  el@play  xbow|hand,el>=6  xbow episodes chosen  agree w/ live play")
    S = {a: [stat(res[(m, *a)]) for m in ms] for a in arms}
    for a in arms:
        g = lambda k: np.nanmean([s[k] for s in S[a]])
        print(f"{a[0]} lead{a[1]}  {g('play'):.3f}     {g('low'):.3f}       {g('el'):.2f}     {g('xb6'):.3f}            {g('ep'):.2f} (n={sum(s['n_ep'] for s in S[a])})            {g('agree'):.3f}")
    def diff(a, b, k):
        v = np.array([x[k] - y[k] for x, y in zip(S[a], S[b])]); v = v[~np.isnan(v)]
        bs = [rng.choice(v, len(v)).mean() for _ in range(4000)]
        return f"{v.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]"
    for nm, a, b in [("model ft-d4 @1.3", ("ft", 1.3), ("d4", 1.3)), ("model ft-d4 @0.5", ("ft", .5), ("d4", .5)),
                     ("finetune ft-d6 @1.3", ("ft", 1.3), ("d6", 1.3)), ("lead 1.3-0.5 d4", ("d4", 1.3), ("d4", .5)),
                     ("lead 1.3-0.5 ft", ("ft", 1.3), ("ft", .5))]:
        print(f"  {nm:20s}", "  ".join(f"{k} {diff(a, b, k)}" for k in ("play", "low", "el", "xb6", "ep")))
print("\nplay rate by elixir (affordable card present), a24+a25 pooled")
for a in arms:
    rows = [x for m in runs["a24"] + runs["a25"] for x in res[(m, *a)] if any(x["d"]["allowed"])]
    print(a, " ".join(f"{e}:{np.mean([x['d']['play'] for x in rows if x['el'] == e]):.2f}({sum(x['el'] == e for x in rows)})" for e in range(1, 11) if any(x["el"] == e for x in rows)))
