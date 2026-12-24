"""Our 8 cards, one at a time, against every card in the game: every tile x landings 1.8-3.0 s (every 0.15 s). Resumable: one line per finished (attack, card).

    ROYALE_RUNTIME=unpinned-linux python sweep_all.py OUT.jsonl WORKERS PART    # PART like 0-39/100: this machine's share, in percent

Attacks: at the left bridge (3,17); cards that may land anywhere also on our left tower (3,6). Enemy level 11 unless study.ELV says otherwise, our real levels.
A run stops above CUT damage (kept as CUT + 1)."""
import json
import multiprocessing as mp
import os
import sys
import time
import zlib

import fast as F
import study as T

CUT = 1500
TICKS = list(range(36, 61, 3))
SKIP = ("Super", "RoyalRecruits_Chess", "SkeletonWarriors_SpookyChess", "MergeMaiden_", "GlobalClone", "GoblinPartyRocket", "WarmSpell", "Mirror", "Clone", "Rage", "Heal")


def base(j):
    e, at = j
    T.ELV.setdefault(e, 11)
    try:
        f = F.Fast(e, at, ["Knight"]); f.begin(0)
        return j, f.finish()
    except Exception as x:
        return j, f"{type(x).__name__} {str(x)[:80]}"


def job(j):
    e, at, card, t = j
    T.ELV.setdefault(e, 11)
    f = F.get(e, tuple(at), card); out = []
    for xy in T.tiles(card):
        d = f.one(t, card, xy, cut=CUT)
        if d is not None: out.append((*xy, min(d, CUT + 1)))
    return j, out


def main():
    os.nice(10)
    out, w, part = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    lo, hi = map(int, part.split("/")[0].split("-"))
    from pipeline import royale_runtime
    royale_runtime.activate()
    from royalegym.rust_engine import RustEngine
    names = [c.name for c in RustEngine().cards() if not c.name.startswith(SKIP) or c.name in ("RageBarbarian",)]
    mine = lambda *k: lo <= zlib.crc32("|".join(map(str, k)).encode()) % 100 <= hi
    done = {tuple(json.loads(l)["key"]) for l in open(out)} if os.path.exists(out) else set()
    t0 = time.time()
    with mp.Pool(w) as p, open(out, "a") as fh:
        B = dict(p.imap_unordered(base, [(e, at) for e in names for at in ((3, 17), (3, 6))], chunksize=2))
        att = [(e, at, b) for (e, at), b in sorted(B.items()) if isinstance(b, int) and b > 0]
        print(len(names), "cards,", len(att), "attacks that hurt a tower; refused or harmless:", sorted({e for e in names if not any(a[0] == e for a in att)}), flush=True)
        jobs = [(e, at, k, t) for e, at, _ in att for k in T.DECK if mine(e, at, k) and (e, str(at), k) not in done for t in TICKS]
        und, acc, n = {(e, at): b for e, at, b in att}, {}, 0
        for (e, at, k, t), r in p.imap(job, jobs, chunksize=1):
            acc[t] = r; n += len(r)
            if len(acc) == len(TICKS):
                fh.write(json.dumps(dict(key=[e, str(at), k], undefended=und[(e, at)], rows=acc)) + "\n"); fh.flush(); acc = {}
                if n % 40 < 3: print(f"{n} sims, {n / (time.time() - t0):.0f}/s", flush=True)
    print(f"DONE {len(jobs)} jobs, {n} sims in {time.time() - t0:.0f} s, {n / (time.time() - t0):.0f}/s", flush=True)


if __name__ == "__main__":
    main()
