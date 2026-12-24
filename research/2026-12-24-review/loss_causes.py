"""What takes our towers? For every burst of princess / king damage in the live logs: the enemy bodies near that tower, our elixir before it, what we had played.
    .venv/bin/python loss_causes.py auto23 auto24 ..."""
import collections
import statistics as st
import sys

sys.path.insert(0, "research/2026-12-22-full-review/scripts/live")
import lib  # noqa: E402

POS = {0: (9, 3), 1: (3.5, 6.5), 2: (14.5, 6.5)}; HP = {0: 4824, 1: 2534, 2: 2534}
dmg, cnt, el0, share, total, unseen = collections.Counter(), collections.Counter(), collections.defaultdict(list), collections.Counter(), 0.0, 0.0
prior = collections.Counter(); tot_el = []; nm = 0
for run in sys.argv[1:]:
    for m in lib.load(run):
        R = [r for r in m["recs"] if r["reads"]["t_sec"] is not None]
        if len(R) < 100: continue
        nm += 1
        for r in R:
            if r["reads"]["elixir"] is not None: tot_el.append(r["reads"]["elixir"])
        for i in range(1, len(R)):
            a, b = R[i - 1]["tower_frac"], R[i]["tower_frac"]
            for k in (0, 1, 2):
                if a[k] is None or b[k] is None or a[k] - b[k] < .01: continue
                d = (a[k] - b[k]) * HP[k]; total += d; who = set()
                for q in R[max(0, i - 3):i + 1]:
                    for u in q["reads"]["units"]:
                        reach = 9.5 if u[0] in ("princess", "x_bow", "mortar", "magic_archer", "dart_goblin", "firecracker", "musketeer", "wizard", "witch", "archer", "electro_wizard", "executioner") else 3.6
                        if u[1] == 1 and ((u[2] - POS[k][0]) ** 2 + (32 - u[3] - POS[k][1]) ** 2) ** .5 <= reach: who.add(u[0])
                if not who: unseen += d; continue
                for w in who: dmg[w] += d / len(who); cnt[w] += 1
                e = [q["reads"]["elixir"] for q in R[max(0, i - 16):max(1, i - 8)] if q["reads"]["elixir"] is not None]
                if e: el0[min(who)].append((st.mean(e), d)); prior["<3" if st.mean(e) < 3 else "3-5" if st.mean(e) < 5 else "5-7" if st.mean(e) < 7 else "7+"] += d
print(nm, "matches; damage per match", round(total / nm), "| no enemy body read near the tower:", f"{unseen / total:.0%} (spells, or units we do not see)")
print("damage share by enemy near the tower:", [(w, f"{v / total:.1%}") for w, v in dmg.most_common(16)])
s = sum(prior.values()); print("our elixir 4-8 s before the damage:", {k: f"{prior[k] / s:.0%}" for k in ("<3", "3-5", "5-7", "7+")},
      "| all reads:", {n: f"{sum(lo <= e < hi for e in tot_el) / len(tot_el):.0%}" for n, lo, hi in (("<3", 0, 3), ("3-5", 3, 5), ("5-7", 5, 7), ("7+", 7, 11))})
