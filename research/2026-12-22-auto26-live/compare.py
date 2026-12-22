"""Per-match live play measures from agent logs, one block of matches per run.

usage: compare.py [RUN ...]     RUN = autoNN (default: auto24 auto25 auto26)
Check: auto24 / auto25 must give X-Bows 2.67 / 1.57, elixir at play 5.35 / 4.59, time at 6+ elixir 37% / 25%
(wiki 2026-12-22-auto25-regression). Only complete matches count (match_end seen).
"""
import json, sys
from pathlib import Path
import numpy as np

LOGS = Path(__file__).resolve().parents[2] / "data" / "live_logs"


def matches(run):
    cur, out = None, []
    for line in open(LOGS / f"{run}.jsonl"):
        r = json.loads(line)
        if r.get("event") == "match_start":
            cur = []
        elif r.get("event") == "match_end" and cur is not None:
            out.append(cur)
            cur = None
        elif "decision" in r and cur is not None:
            cur.append(r)
    return out


def stats(m):
    plays = [r for r in m if r["decision"]["play"]]
    ok = [r for r in plays if r.get("accepted")]
    # definitions of 2026-12-22-auto25-regression/elixir_rollout.py: accepted plays, reads with a full hand
    el = [r["reads"]["elixir"] for r in m if r["reads"]["elixir"] is not None and None not in r["reads"]["hand"]]
    pel = [r["reads"]["elixir"] for r in ok if r["reads"]["elixir"] is not None]
    card = lambda c: sum(r["decision"].get("card") == c for r in ok)
    return dict(plays=len(plays), accepted=len(ok) / max(1, len(plays)), xbow=card("x_bow"), log=card("the_log"),
                el_play=np.mean(pel), t6=np.mean([e >= 6 for e in el]),
                barrel=sum(r["decision"].get("rule") == "barrel" for r in plays))


if __name__ == "__main__":
    for run in sys.argv[1:] or ["auto24", "auto25", "auto26"]:
        S = [stats(m) for m in matches(run) if len(m) > 20]   # auto25 holds an empty one
        if not S:
            print(run, "no complete match yet")
            continue
        print(f"{run} n={len(S)}", "  ".join(f"{k} {np.mean([s[k] for s in S]):.2f}" for k in S[0]))
