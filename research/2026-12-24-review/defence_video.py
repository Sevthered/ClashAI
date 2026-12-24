"""run_live itself on saved phone frames with the defence check on: real reader, model, loop and simulator, fake phone and clock.   .venv/bin/python defence_video.py auto29:2 auto29:7"""
import json
import sys
import tempfile

ROOT = "/Users/sebastian/ClashAI/"
sys.argv, WHAT = [ROOT + "research/2026-12-22-full-review/scripts/live/x"], sys.argv[1:]
sys.path[:0] = [ROOT, ROOT + "research/2026-12-22-full-review/scripts/live"]
import sim as S  # noqa: E402  (scripts/live/sim.py)
import lib  # noqa: E402
import pipeline.live.agent as A  # noqa: E402

main = A.main
for what in WHAT:
    run, n = what.split(":"); m = lib.load(run)[int(n) - 1]; R = [r for r in m["recs"] if r["reads"]["t_sec"] is not None]
    log = tempfile.mktemp(suffix=".jsonl")

    def go(argv):                                              # the harness is older than PhoneLink's open / close
        L = S.SL.ScrcpyLink; L.open, L.close = lambda s: s, lambda s: None
        return main([*argv, "--defence-check", "on"])
    A.main = go
    taps, rc = S.run("a" + run[4:], R[0]["t_host"] - 1, R[min(len(R) - 1, 100)]["t_host"], extra=(("matches", 1),), log=log)
    ev = [json.loads(x) for x in open(log)]
    D = [e for e in ev if e.get("defence")]
    print(what, rc, "| reads", sum("reads" in e for e in ev), "| plays", sum(bool(e.get("decision", {}).get("play")) for e in ev), "| checks", len(D), "| swaps", sum(e["defence"].get("acted", False) for e in D))
    for e in D: print("   ", round(e["reads"]["t_sec"], 1), e["defence"], "\n        tapped:", e["decision"]["card"], e["decision"]["x"], e["decision"]["y"], "from", e["decision"].get("swapped_from"), "card px", e.get("card_px"), "accepted", e.get("accepted"))
