"""Every Hog Rider of a live run and what we did:  .venv/bin/python hog_report.py auto30"""
import json
import sys

sys.path.insert(0, "research/2026-12-22-full-review/scripts/live")
import lib  # noqa: E402

for m in lib.load(sys.argv[1]):
    R = [r for r in m["recs"] if r["reads"]["t_sec"] is not None]; last = -99
    res = [e for e in m["ev"] if e.get("crowns")]
    print(f"match {m['n']}: {len(R)} reads, {sum(bool(r.get('accepted')) for r in R)} plays, Teslas on the Hog corner {sum(bool(r['decision'].get('hog_tesla')) for r in R)}", [e["crowns"] for e in res])
    for i, r in enumerate(R):
        h = [u for u in r["reads"]["units"] if u[1] == 1 and u[0] in ("hog_rider", "hog")]
        if not h: continue
        t = r["t_host"]; fresh = t - last > 6; last = t
        if not fresh: continue
        aft = [q for q in R[i:] if q["t_host"] - t <= 12]
        p = [(round(q["t_host"] - t, 1), q["decision"]["card"], round(q["decision"]["x"] * 18, 1), round(32 - q["decision"]["y"] * 32, 1), q["decision"].get("rule") or "model",
              "" if q.get("accepted") else "NOT CONFIRMED") for q in aft if q["decision"]["play"] and "x" in q["decision"] and q["t_host"] - t <= 6]
        a, b = r["tower_frac"], aft[-1]["tower_frac"]
        dmg = [round((x - y) * k) if None not in (x, y) else None for x, y, k in zip(a[:3], b[:3], (4824, 2534, 2534))]
        print(f"   t={r['reads']['t_sec']:.0f} Hog at column {h[0][2]:.1f}, row {32 - h[0][3]:.1f}, elixir {r['reads']['elixir']}, Tesla in hand {'tesla' in r['reads']['hand']} | {p} | tower damage in 12 s K/L/R {dmg}")
