"""Two of our cards against the attacks one card does not stop. A search, not an exhaustive sweep (that is ~10^8 plays a pair).

    ROYALE_RUNTIME=unpinned-linux python pairs.py OUT.jsonl WORKERS [ATTACK ...]

Per attack and pair: N_RANDOM random plays (order, two tiles, gap), then hill steps from the best KEEP (one tile or one gap step at a time), then the best ROBUST_N
again with timing error: first landing 1.8 / 2.4 / 3.0 s, gap -0.25 / 0 / +0.25 s (9 runs). Reported: the lowest robust mean. The pair's own random numbers are fixed,
so a run repeats. Gaps start at 0.5 s: the live agent decides twice a second."""
import itertools
import json
import multiprocessing as mp
import os
import random
import sys
import time

import fast as F
import study as T

HARD = ["Pekka", "ThreeMusketeers", "RoyalRecruits", "AngryBarbarians", "RoyalGiant", "Golem", "ElectroGiant", "GoblinPartyHut", "PrinceBuff"]
PART = ["Rascals", "GoblinGiant", "ElixirGolem", "LavaHound", "BarbarianHut", "BarbarianLauncher", "RoyalHogs", "Princess", "BlowdartGoblin"]
GAPS = (10, 20, 30, 45, 60, 80)
N_RANDOM, KEEP, STEPS, ROBUST_N, CUT, T0 = 800, 12, 3, 8, 1500, 36
BLOCK = ("Tesla", "Xbow", "Fireball", "Log")


def run(f, cards, p, t=T0, dg=0):
    """p = (x1, y1, x2, y2, gap) -> damage, CUT + 1 when more, None when a card was refused or moved."""
    x1, y1, x2, y2, g = p
    f.begin(t)
    for slot, (card, x, y, wait) in enumerate(((cards[0], x1, y1, g + dg), (cards[1], x2, y2, 0))):
        X, Y = T.c(x), T.c(y); ok, rx, ry = f.play(slot, X, Y, wait)
        if not ok or (card not in BLOCK and (rx, ry) != (X, Y)): return None
    return min(f.finish(cut=CUT), CUT + 1)


def job(j):
    e, a, b = j
    T.ELV.setdefault(e, 11); rng = random.Random(f"{e}|{a}|{b}"); n = 0; res = []
    for cards in ((a, b), (b, a)):
        f = F.Fast(e, (3, 17), list(cards)); t1, t2 = T.tiles(cards[0]), T.tiles(cards[1]); s1, s2 = set(t1), set(t2); seen = {}

        def score(p):
            if p not in seen: seen[p] = run(f, cards, p)
            return seen[p]
        for _ in range(N_RANDOM // 2): score((*rng.choice(t1), *rng.choice(t2), rng.choice(GAPS)))
        for _ in range(STEPS):
            top = sorted((v, p) for p, v in seen.items() if v is not None)[:KEEP]
            for v, (x1, y1, x2, y2, g) in top:
                if v > CUT: continue
                i = GAPS.index(g)
                for q in [(x1 + dx, y1 + dy, x2, y2, g) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))] + \
                         [(x1, y1, x2 + dx, y2 + dy, g) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))] + [(x1, y1, x2, y2, GAPS[k]) for k in (i - 1, i + 1) if 0 <= k < len(GAPS)]:
                    if q[:2] in s1 and q[2:4] in s2: score(q)
        n += len(seen)
        for v, p in sorted((v, p) for p, v in seen.items() if v is not None)[:ROBUST_N]:
            if v > CUT: break
            r = [run(f, cards, p, t, dg) for t in (36, 48, 60) for dg in (-5, 0, 5)]; n += 9
            r = [CUT + 1 if x is None else x for x in r]
            res.append((sum(r) / 9, max(r), v, cards, p))
    res.sort(key=lambda z: (z[0], z[1]))
    return dict(attack=e, pair=[a, b], cost=T.COST[a] + T.COST[b], sims=n, best=res[:5])


def main():
    os.nice(15)
    out, w = sys.argv[1], int(sys.argv[2]); atts = sys.argv[3:] or HARD + PART
    done = {(r["attack"], *r["pair"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    jobs = [(e, a, b) for e in atts for a, b in itertools.combinations(T.DECK, 2) if T.COST[a] + T.COST[b] <= 10 and (e, a, b) not in done]
    t0, n = time.time(), 0
    with mp.Pool(w) as p, open(out, "a") as fh:
        for i, r in enumerate(p.imap_unordered(job, jobs), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush(); n += r["sims"]
            if i % 14 == 0: print(f"{i}/{len(jobs)} pairs, {n} sims, {n / (time.time() - t0):.0f}/s", flush=True)
    print(f"DONE {n} sims in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
