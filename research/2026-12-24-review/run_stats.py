"""Damage given and taken, spending and X-Bows per match, by run: a steadier yardstick than wins.   .venv/bin/python run_stats.py auto23 auto24 ..."""
import json
import statistics as st
import sys

sys.path.insert(0, "research/2026-12-22-full-review/scripts/live")
import lib  # noqa: E402


def match(m):
    R = [r for r in m["recs"] if r["reads"]["t_sec"] is not None]
    if len(R) < 100: return None
    f = [[x if x is not None else 1.0 for x in r["tower_frac"]] for r in R]; mins = max(r["reads"]["t_sec"] for r in R) / 60
    lost = lambda k: sum(1 - min(g[i] for g in f[-20:]) for i in k)
    P = [r for r in R if r["decision"]["play"] and r.get("accepted")]; el = [r["reads"]["elixir"] for r in P if r["reads"]["elixir"] is not None]
    return dict(taken=lost((1, 2)), given=lost((4, 5)), plays=len(P) / mins, xbow=sum(r["decision"].get("card") == "x_bow" for r in P), el=st.mean(el),
                full=st.mean(r["reads"]["elixir"] == 10 for r in R), mins=mins)


G = {}
for run in sys.argv[1:]:
    v = [x for x in map(match, lib.load(run)) if x]; G[run] = v
    print(run, "n", len(v), {k: round(st.mean(x[k] for x in v), 2) for k in v[0]})
for name, runs in (("before the 12-23 fixes (d256x4)", ("auto23", "auto24", "auto26", "auto27")), ("after", ("auto28", "auto29", "auto30"))):
    v = [x for r in runs for x in G.get(r, [])]
    if v: print(name, "n", len(v), {k: f"{st.mean(x[k] for x in v):.2f} +-{2 * st.stdev(x[k] for x in v) / len(v) ** .5:.2f}" for k in v[0]})
