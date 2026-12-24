"""When would the win-condition guard fire on the 39 lone Hogs: as it is (two reads in a row) v remembering the last sighting for MEM_S seconds?"""
import json
import statistics as st
import sys

sys.path[:0] = [".", "research/2026-12-22-full-review/scripts/live"]
import lib  # noqa: E402
import pipeline.live.guards as G  # noqa: E402
from types import SimpleNamespace as N  # noqa: E402


class Mem(G.WinconWatch):
    mem_s = 1.3

    def update(self, t, units):
        old = getattr(self, "_seen", [])
        cur = [(d.bab, d.x * 18, d.y * 32) for d in units if d.side == 1 and d.bab in G.WINCON and not d.held]
        # an unseen unit walks on: a match may be further down by up to 2.2 tiles/s
        self._prev = [(n, x, y) for n, x, y, s in old if 0 < t - s <= self.mem_s]
        r = super().update(t, units)
        self._seen = [o for o in old if t - o[3] <= self.mem_s] + [(*c, t) for c in cur]
        return r


ATT = [o for o in json.load(open("data/attacks_study.json")) if o["card"] == "HogRider" and not o["others"] and 16.4 <= o["y"] <= 18.7]
M, res = {}, {"now": [], "memory": []}
for o in ATT:
    M.setdefault(o["run"], None)
    if M[o["run"]] is None: M[o["run"]] = lib.load(o["run"])
    recs = [r for r in M[o["run"]][o["match"] - 1]["recs"] if r["reads"]["t_sec"] is not None]
    i = next(k for k, r in enumerate(recs) if r["reads"]["t_sec"] == o["t"]); t0 = recs[i]["t_host"]
    for name, W in (("now", G.WinconWatch()), ("memory", Mem())):
        hit = None
        for r in recs[max(0, i - 4):i + 12]:
            us = [N(bab=u[0], side=u[1], x=u[2] / 18, y=u[3] / 32, held=False) for u in r["reads"]["units"]]
            if W.update(r["t_host"], us) is not None and hit is None and r["t_host"] >= t0: hit = round(r["t_host"] - t0, 2)
        res[name].append(hit)
for k, v in res.items():
    s = sorted(9 if x is None else x for x in v)
    print(k, "n", len(v), "median", s[len(s) // 2], "| within 0.6 s", sum(x <= .6 for x in s), "| within 1.1 s", sum(x <= 1.1 for x in s), "| over 1.3 s", sum(1.3 < x < 9 for x in s), "| never", sum(x == 9 for x in s))
print("changed:", [(o["run"], o["match"], round(o["t"]), a, b, "tesla" in o["hand"], o["elixir"]) for o, a, b in zip(ATT, *res.values()) if a != b])
