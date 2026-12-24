"""What do our card levels cost? Best-tile damage of each card against common attacks at our real levels and with every card (and tower) at 11.
    ROYALE_RUNTIME=unpinned-linux python levels.py        (~1.5 min, 8 workers)"""
import collections
import multiprocessing as mp
import os
import statistics as st

import sys

sys.path.insert(0, __file__.replace("2026-12-24-review/levels.py", "2026-12-24-placement-sweep"))
import fast as F  # noqa: E402
import study as T  # noqa: E402

ATT = ["HogRider", "RoyalHogs", "Witch", "MiniPekka", "MegaKnight", "Balloon", "Barbarians", "AngryBarbarians", "Prince", "Giant", "Valkyrie", "GoblinGang",
       "Bowler", "Princess", "Wizard", "Knight", "BattleRam", "RoyalGiant"]
REAL = dict(T.LV); CUT = 2000


def job(j):
    e, card, lv = j
    T.LV.update(REAL if lv == "real" else {k: 11 for k in REAL}); T.ELV[e] = 11
    f = F.Fast(e, (3, 17), [card])
    if lv != "real":
        f.kw["tower_levels"] = [11, 11]; f.begin(0); f.full = f.read().players[0].tower_hp
    acc = collections.defaultdict(list)
    for t in (36, 48, 60):
        for xy in T.tiles(card):
            d = f.one(t, card, xy, cut=CUT)
            if d is not None: acc[xy].append(min(d, CUT))
    return j, min(st.mean(v) for v in acc.values() if len(v) == 3)


if __name__ == "__main__":
    os.nice(10)
    with mp.Pool(8) as p: R = dict(p.imap_unordered(job, [(e, k, l) for e in ATT for k in T.DECK for l in ("real", "11")]))
    for k in T.DECK:
        a, b = [R[(e, k, "real")] for e in ATT], [R[(e, k, "11")] for e in ATT]
        print(f"{k:14s} level {REAL[k]:2d}: mean best-tile damage {st.mean(a):5.0f} -> {st.mean(b):5.0f} at 11 | attacks stopped (<= 100) {sum(x <= 100 for x in a):2d} -> {sum(x <= 100 for x in b):2d} of {len(ATT)}")
