"""Exhaustive placement sweep in RoyaleSim: one enemy card, every own tile x every reaction tick, what our towers lose.

    ROYALE_RUNTIME=unpinned-linux .venv/bin/python research/2026-12-24-placement-sweep/sweep.py --enemy Princess --at 14.5,17.5 --card Bats

Level 11, towers alone otherwise, both sides at 10 elixir, no command delay. Our side = Blue (low y); tiles are (column, row) with the centre at
+0.5. The window: from --first-s to the tick the undefended enemy first damages a tower (the clips' "placements you can react to")."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline import royale_runtime  # noqa: E402

S = 18000
FILL = ["Knight", "Archer", "Giant", "Fireball", "Musketeer", "MiniPekka", "Arrows", "Cannon", "Zap"]


class Sim:
    def __init__(self, enemy: str, at, cards, level: int = 11):
        royale_runtime.activate()
        from royalegym.protocol import DeployCommand, MatchSetup
        from royalegym.rust_engine import RustEngine
        self.Cmd, self.e = DeployCommand, RustEngine()
        self.ids = {c.name: i for i, c in enumerate(self.e.cards())}
        self.enemy, self.at = enemy, (int(at[0] * S), int(at[1] * S))
        decks = [self._deck(cards), self._deck([enemy])]
        self.setup = MatchSetup(decks=decks, shuffle=0, start_tick=100,   # plays are refused before tick 90
                                 elixir_milli=[10000, 10000], levels=[[level] * 8] * 2,
                                tower_levels=[level, level])

    def _deck(self, first):
        names = list(first) + [f for f in FILL if f not in first]
        return [self.ids[n] for n in names[:8]]

    def start(self, seed: int = 0):
        self.e.reset(seed, self.setup)
        r = self.e.step([self.Cmd(1, 0, *self.at)], 0)
        assert r[0].status == 0, ("enemy play refused", r)

    def hp(self, st=None):
        return list((st or self.e.state()).players[0].tower_hp)

    def run(self, max_ticks: int = 1200, chunk: int = 10, zero: bool = False):
        """Until no enemy body is left (projectiles included) or max_ticks: our towers' HP and the end tick. ``zero``: stop at the
        first tower damage (only "full defence or not" is wanted; several times faster)."""
        full = self.hp() if zero else None
        for _ in range(max_ticks // chunk):
            self.e.step([], chunk)
            st = self.e.state()
            if zero and self.hp(st) != full:
                break
            if not any(x.team == 1 and x.tower_slot < 0 for x in st.entities) and not st.projectiles and not st.spells:
                break
        return self.hp(st), st.tick


def first_hit(sim: Sim, max_ticks: int = 600) -> int:
    sim.start()
    full = sim.hp()
    for t in range(1, max_ticks):
        sim.e.step([], 1)
        if sim.hp() != full:
            return t
    raise SystemExit("the undefended enemy never hit a tower")


def tiles(sim: Sim, slot: int = 0):
    sim.start()
    # own side only: a tap beyond the river is snapped back to row 14
    return [(x, y) for y in range(15) for x in range(18)
            if sim.e.check_deploy(sim.Cmd(0, slot, int((x + .5) * S), int((y + .5) * S))) == 0]


_W = {}


def _init(a):
    _W["sim"], _W["zero"] = Sim(a.enemy, a.at, [c for c in (a.card, a.card2) if c]), a.zero


def _tick(job):
    t, tl = job
    s = _W["sim"]
    s.start()
    full = s.hp()
    s.e.step([], t)
    blob, out = s.e.save_state(), []
    for x, y in tl:
        s.e.load_state(blob)
        r = s.e.step([s.Cmd(0, 0, int((x + .5) * S), int((y + .5) * S))], 0)
        if r[0].status != 0:
            out.append((t, x, y, None, None)); continue
        hp, end = s.run(zero=_W["zero"])
        out.append((t, x, y, sum(full) - sum(hp), end))
    return out


def _pair(job):
    """Both cards on the same tick: the first on tile (x, y), the second on every tile."""
    t, (x, y), tl = job
    s = _W["sim"]
    s.start(); s.e.step([], t)
    s.e.step([s.Cmd(0, 0, int((x + .5) * S), int((y + .5) * S))], 0)
    blob, out = s.e.save_state(), []
    for x2, y2 in tl:
        s.e.load_state(blob)
        r = s.e.step([s.Cmd(0, 1, int((x2 + .5) * S), int((y2 + .5) * S))], 0)
        full = s.hp()
        hp, end = s.run(zero=_W["zero"]) if r[0].status == 0 else ([None], None)
        out.append((t, x, y, x2, y2, None if end is None else sum(full) - sum(hp), end))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enemy", required=True); ap.add_argument("--card", required=True)
    ap.add_argument("--at", type=lambda v: tuple(map(float, v.split(","))), required=True)
    ap.add_argument("--first-s", type=float, default=1.0); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--card2", help="a second card on the same tick; needs --pair-s"); ap.add_argument("--pair-s", type=float, nargs="+")
    ap.add_argument("--first-tiles", type=json.loads, help="--card2: only these tiles for the first card, [[x, y], ...]")
    ap.add_argument("--zero", action="store_true", help="only full defence or not"); ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--jitter", type=int, default=5, help="ticks around the wanted time the play may land (for the robust score)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    s = Sim(a.enemy, a.at, [c for c in (a.card, a.card2) if c])
    hit, tl = first_hit(s), tiles(s)
    s.start(); full = s.hp(); base, _ = s.run()
    ticks = list(range(round(a.first_s * 20), hit, a.every))
    print(json.dumps({"enemy": a.enemy, "card": a.card, "first_hit_s": hit / 20, "tiles": len(tl), "ticks": len(ticks),
                      "placements": len(tl) * len(ticks), "tower_hp": full, "undefended_damage": sum(full) - sum(base),
                      "delay": s.e._battle.command_delay_ticks()}), flush=True)
    t0 = time.time()
    if a.card2:
        jobs = [(round(p * 20), tuple(xy), tl) for p in a.pair_s for xy in (a.first_tiles or tl)]
        with mp.Pool(a.workers, _init, (a,)) as p:
            rows = [r for part in p.imap_unordered(_pair, jobs) for r in part]
        ok = sorted(r for r in rows if r[5] == 0)
        print(json.dumps({"seconds": round(time.time() - t0, 1), "pairs": len(rows), "per_s": round(len(rows) / (time.time() - t0)),
                          "refused": sum(r[5] is None for r in rows), "full_defences": len(ok),
                          "which (s, x, y, x2, y2)": [(r[0] / 20, *r[1:5]) for r in ok[:30]]}))
        if a.out:
            a.out.write_text(json.dumps(sorted(rows, key=lambda r: r[:5])))
        return
    with mp.Pool(a.workers, _init, (a,)) as p:
        rows = [r for part in p.imap_unordered(_tick, [(t, tl) for t in ticks]) for r in part]
    ok = sorted(r for r in rows if r[3] == 0)
    print(json.dumps({"seconds": round(time.time() - t0, 1), "per_s": round(len(rows) / (time.time() - t0)),
                      "refused": sum(r[3] is None for r in rows), "full_defences": len(ok),
                      "which (s, column, row)": [(r[0] / 20, r[1], r[2]) for r in ok[:40]]}))
    if not a.zero:
        dmg = {(r[0], r[1], r[2]): r[3] for r in rows if r[3] is not None}
        best = min(dmg.items(), key=lambda kv: kv[1])
        rob = {}
        for t, x, y in dmg:
            near = [dmg[(u, x, y)] for u in range(t - a.jitter, t + a.jitter + 1) if (u, x, y) in dmg]
            if t - a.jitter >= ticks[0] and t + a.jitter <= ticks[-1]:
                rob[(t, x, y)] = (sum(near) / len(near), max(near))
        b2 = min(rob.items(), key=lambda kv: kv[1]) if rob else None
        k = lambda v: (v[0] / 20, v[1], v[2])
        print(json.dumps({"best_exact": [k(best[0]), best[1]], "best_robust": b2 and [k(b2[0]), [round(v) for v in b2[1]]],
                          "the exact best, robustly": rob.get(best[0]) and [round(v) for v in rob[best[0]]]}))
    if a.out:
        a.out.write_text(json.dumps({"first_hit": hit, "tiles": tl, "rows": sorted(rows, key=lambda r: r[:3])}))


if __name__ == "__main__":
    main()
