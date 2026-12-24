"""The sweep's inner loop, made fast. Same results as sweep.py / study.py (check: ``python fast.py check table.json``), except that a run stops when one of our
towers falls: such a placement counts as LOST (damage reported as the tower's HP or more, never compared further).

What it saves (Ryzen 5800X, 2026-12-24): loading a snapshot parses 48 KB of JSON (2.4 ms); a reset and replay to the same tick is 0.19 ms + 12.8 us a tick;
states are read with a struct that skips what is not needed."""
import json
import multiprocessing as mp
import os
import sys
import time

import msgspec

import study as T


class _E(msgspec.Struct, array_like=True):
    uid: int
    team: int
    kind: int
    card: int
    slot: int


class _P(msgspec.Struct):
    tower_hp: list[int]


class _S(msgspec.Struct):
    players: list[_P]
    entities: list[_E]
    spells: list[msgspec.Raw]
    projectiles: list[msgspec.Raw]


_DEC = msgspec.json.Decoder(_S)
CHUNK, MAX_TICKS = 20, 800


class Fast:
    def __init__(self, enemy, at, cards, spawns=()):
        f = T.Fight(enemy, at, cards, spawns)
        self.f, self.b, s = f, f.e._battle, f.setup
        self.args = (0, [list(d) for d in s.decks], 0, s.start_tick, list(s.elixir_milli), None, [(p.team, p.card_id, p.x, p.y, p.hp) for p in s.spawns])
        self.kw = dict(levels=[list(v) for v in s.levels], tower_levels=list(s.tower_levels))
        self.cmd = (1, 0, *f.at)
        self.begin(0); self.full = self.read().players[0].tower_hp

    def read(self):
        return _DEC.decode(self.b.state_json())

    def begin(self, t):
        self.b.reset(*self.args, **self.kw)
        if self.b.step([self.cmd], t)[0][1] != 0: raise ValueError("enemy play refused")

    def play(self, slot, x, y, ticks=0):
        """Our card at subtiles x, y -> (accepted, landed x, landed y)."""
        r = self.b.step([(0, slot, x, y)], ticks)[0]
        return r[1] == 0, r[3], r[4]

    def finish(self, zero=False, cut=None):
        """Damage to our towers. ``zero``: stop at the first damage. ``cut``: stop once the damage passes it. Stops when a tower falls."""
        full = self.full
        for _ in range(MAX_TICKS // CHUNK):
            self.b.step([], CHUNK)
            s = self.read(); hp = s.players[0].tower_hp
            if (zero and hp != full) or 0 in hp or (cut and sum(full) - sum(hp) > cut): break
            if not s.spells and not s.projectiles and not any(e.team == 1 and e.slot < 0 for e in s.entities): break
        return sum(full) - sum(hp)

    def one(self, t, card, xy, zero=False, cut=None):
        self.begin(t); x, y = T.c(xy[0]), T.c(xy[1])
        ok, rx, ry = self.play(0, x, y)
        if not ok or (card not in ("Tesla", "Xbow", "Fireball", "Log") and (rx, ry) != (x, y)): return None
        return self.finish(zero, cut)


_F = {}


def get(enemy, at, card):
    k = (enemy, at, card)
    if k not in _F: _F.clear(); _F[k] = Fast(enemy, at, [card])
    return _F[k]


def job(j):
    enemy, x, y, card, t = j
    f = get(enemy, (x, y), card)
    return j, [(a, b, d) for a, b in T.tiles(card) if (d := f.one(t, card, (a, b))) is not None]


if __name__ == "__main__":
    os.nice(10)
    old = json.load(open(sys.argv[2])); step = int(sys.argv[3]) if len(sys.argv) > 3 else 1; w = int(sys.argv[4]) if len(sys.argv) > 4 else 14
    rows = old["rows"][::step]; t0 = time.time()
    with mp.Pool(w) as p: new = p.map(job, [tuple(r[0]) for r in rows], chunksize=2)
    dt = time.time() - t0; n = bad = lost = 0; ex = []
    TOWER = 2534
    for (j, o), (_, v) in zip(rows, new):
        o, v = {tuple(q[:2]): q[2] for q in o}, {q[:2]: q[2] for q in v}
        assert o.keys() == v.keys(), j
        for k in o:
            n += 1
            if o[k] >= TOWER or v[k] >= TOWER:
                lost += 1; same = v[k] <= o[k] and o[k] >= TOWER
            else: same = o[k] == v[k]
            if not same: bad += 1; ex.append((j, k, o[k], v[k]))
    print(f"{n} placements, {lost} lost a tower, {bad} differ; {dt:.0f} s, {n / dt:.0f} sims/s with {w} workers", ex[:5])
