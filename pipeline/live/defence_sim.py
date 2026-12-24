"""Simulator side of the defence check (pipeline.live.defence): plays short fights in RoyaleSim and says what our towers lose.

Runs in the SIMULATOR's Python (royalesim + royalegym, no torch), started by ``defence.SimPool``:

    ROYALE_RUNTIME=unpinned-linux <sim python> -m pipeline.live.defence_sim WORKERS

One JSON object a line on stdin, ``{"id": n, "fights": [...]}``; one a line on stdout, ``{"id": n, "damage": [...]}`` (null = that fight could not be set up).
A fight (all tiles in our own frame: column from the left, row from our back line, a tile's middle at +0.5):

    enemy, at [x, y]        the attacking card (simulator name) and the tile it was played on, at tick 0; enemy null = no card, only ``foes``
    foes [[body, x, y, share], ..]   (optional) enemy bodies standing on the board at tick 0, by the engine's body name, with this share of their full HP
    enemy_level, levels     its level; {our card: level} for the 8 cards of our deck
    tower_level, tower_hp   our princesses' level; our [king, left, right] HP now, 0 = fallen
    foe_towers [1, 1, 0]    (optional) their king / left / right still standing, sides as WE see them: a fallen princess opens her pocket to us
    fall                    (optional) added to the damage for a princess we lose, five times that for the king
    both                    (optional) answer [what our towers lose (with ``fall``), what theirs lose]; the fight then runs to ``until`` whatever happens
                            (only our king's fall ends it), so that every play is judged over the same time
    placed                  (optional) answer how many foes the engine took, without a fight (tests)
    strict                  (optional) null when a play is refused or a troop lands elsewhere than asked, instead of playing on without it
    own [[card, x, y], ..]  our bodies already on the board
    plays [[card, x, y, tick], ..]   our plays, landing at that tick
    until                   (optional) stop at this tick; without it the fight runs until the attack is dead, a tower falls or 40 s have passed

Same loop and the same numbers as research/2026-12-24-placement-sweep/fast.py (test_live_defence.py): reset and replay instead of loading a snapshot."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys

import msgspec

TILE = 18000
START_TICK, CHUNK, MAX_TICKS = 100, 20, 800          # no card may be played before tick 90; a fight is watched for 40 s at most
PLACED_BY_GAME = ("Tesla", "Xbow", "Fireball", "Log")     # buildings go to the nearest free corner, there as on the phone; spells land anywhere
FILL = ("Knight", "Archer", "Giant", "Fireball", "Musketeer", "MiniPekka", "Arrows", "Cannon", "Zap")


class _Body(msgspec.Struct, array_like=True):
    uid: int
    team: int
    kind: int
    card: int
    slot: int


class _Player(msgspec.Struct):
    tower_hp: list[int]


class _State(msgspec.Struct):                        # only what a fight reads: the rest of the state is skipped, not decoded
    players: list[_Player]
    entities: list[_Body]
    spells: list[msgspec.Raw]
    projectiles: list[msgspec.Raw]


class Arena:
    """One engine, reset for every fight."""

    def __init__(self):
        from pipeline import royale_runtime
        royale_runtime.activate()
        from royalegym.rust_engine import RustEngine
        self.engine = RustEngine(); self.battle = self.engine._battle
        self.ids = {c.name: i for i, c in enumerate(self.engine.cards())}; self.full_hp: dict = {}
        self.decode = msgspec.json.Decoder(_State).decode
        self.k_of_slot = self.engine.slot_of_k[0]                     # tower_hp goes in in the engine's own order

    def body(self, name: str, x: float, y: float, share: float, level: int):
        """An enemy body as the engine takes it; None when it has no such body. Champions start at level 11."""
        for lv in (level, 11):
            try: return (name, 1, int(x * TILE), int(y * TILE), self.body_hp(name, lv, share), lv, 0)
            except ValueError: pass
        return None

    def body_hp(self, body: str, level: int, share: float) -> int:
        """HP for ``share`` of a body's full HP (-1, the engine's "full", for 1)."""
        if share >= 1: return -1
        if (body, level) not in self.full_hp:
            deck = [self.ids[c] for c in FILL[:8]]
            self.battle.reset(0, [deck, deck], 0, START_TICK, [10000, 10000], None, [], unit_spawns=[(body, 1, 9 * TILE, 22 * TILE, -1, level, 0)])
            self.full_hp[(body, level)] = next(e[8] for e in json.loads(self.battle.state_json())["entities"] if e[1] == 1 and e[4] < 0)
        return max(1, round(self.full_hp[(body, level)] * share))

    def state(self):
        return self.decode(self.battle.state_json())

    def fight(self, f: dict) -> int:
        b, ours = self.battle, list(f["levels"])
        first = list(dict.fromkeys(p[0] for p in f["plays"]))          # the cards to play go to the front of the hand
        deck = first + [c for c in ours if c not in first]
        foe = [f["enemy"]] * (f["enemy"] is not None) + [c for c in FILL if c != f["enemy"]]
        hp = [int(v) for v in f["tower_hp"]]
        spawns = [(0, self.ids[c], int(x * TILE), int(y * TILE), -1) for c, x, y in f.get("own", ())]
        setup = dict(levels=[[f["levels"][c] for c in deck], [f["enemy_level"]] * 8], tower_levels=[f["tower_level"], 11])
        decks = [[self.ids[c] for c in deck], [self.ids[c] for c in foe[:8]]]
        up = f.get("foe_towers", (1, 1, 1)); foe_hp = [10 ** 5 if up[0] else 1, 10 ** 5 * bool(up[2]), 10 ** 5 * bool(up[1])]      # slots are named from each owner's side
        full = [[hp[s] for s in self.k_of_slot], [foe_hp[s] for s in self.engine.slot_of_k[1]]]
        good = []
        for s in spawns:                                               # a misread body the engine refuses (on water, in a tower) is left out
            try:
                b.reset(0, decks, 0, START_TICK, [10000, 10000], full, good + [s], **setup); good.append(s)
            except ValueError:
                pass
        foes = [q for q in (self.body(n, x, y, share, f["enemy_level"]) for n, x, y, share in f.get("foes", ())) if q is not None]
        if foes:
            stand = []
            for s in foes:                                             # as for our own: what the engine refuses is left out
                try:
                    b.reset(0, decks, 0, START_TICK, [10000, 10000], full, good, unit_spawns=stand + [s], **setup); stand.append(s)
                except ValueError:
                    pass
            setup["unit_spawns"] = stand
        if f.get("placed"): return len(setup.get("unit_spawns", ()))
        b.reset(0, decks, 0, START_TICK, [10000, 10000], full, good, **setup)
        if f["enemy"] is not None:
            x, y = f["at"]
            if b.step([(1, 0, int(x * TILE), int(y * TILE))], 0)[0][1] != 0:
                raise ValueError("the enemy card cannot be played there")
        start = self.state().players; before, theirs, now = list(start[0].tower_hp), sum(start[1].tower_hp), 0
        for card, px, py, tick in f["plays"]:
            tick = max(now, int(tick)); b.step([], tick - now); now = tick
            r = b.step([(0, first.index(card), int(px * TILE), int(py * TILE))], 0)[0]          # refused (elixir, a tower's ground): it is simply not played
            if f.get("strict") and (r[1] != 0 or card not in PLACED_BY_GAME and max(abs(r[3] / TILE - px), abs(r[4] / TILE - py)) > 0.6):
                raise ValueError(f"{card} does not land at {px}, {py}")
        after = before
        steps = MAX_TICKS // CHUNK if f.get("until") is None else max(0, int(f["until"]) - now) // CHUNK
        for _ in range(steps):
            b.step([], CHUNK); s = self.state(); after = s.players[0].tower_hp
            if f.get("both"):
                if after[0] <= 0: break
                continue
            if any(p > 0 >= q for p, q in zip(before, after)): break                      # a standing tower fell
            if not s.spells and not s.projectiles and not any(e.team == 1 and e.slot < 0 for e in s.entities): break
        lost = sum(before) - sum(max(q, 0) for q in after)
        lost += int(f.get("fall", 0)) * sum((5 if s == 0 else 1) for s, (p, q) in enumerate(zip(before, after)) if p > 0 >= q)
        return [lost, theirs - sum(max(q, 0) for q in self.state().players[1].tower_hp)] if f.get("both") else lost


_ARENA = None


def _fight(f: dict):
    global _ARENA
    if _ARENA is None: _ARENA = Arena()
    try:
        return _ARENA.fight(f)
    except Exception as e:                                             # one fight must never end the process
        print(f"fight failed: {type(e).__name__} {e}", file=sys.stderr); return None


def _warm(_):
    return _fight(dict(enemy="Knight", at=[3.5, 17.5], enemy_level=11, levels={c: 11 for c in ("Knight", "Archer", "Tesla", "Xbow", "Skeletons", "ElectroSpirit", "Log", "Fireball")},
                       tower_level=11, tower_hp=[4824, 3052, 3052], own=[], plays=[["Knight", 3.5, 9.5, 36]]))


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    out, sys.stdout = sys.stdout, sys.stderr                           # nothing but answers on the pipe
    with mp.get_context("spawn").Pool(n) as pool:
        pool.map(_warm, range(n * 4), chunksize=1)
        print(json.dumps({"ready": n}), file=out, flush=True)
        for line in sys.stdin:
            q = json.loads(line)
            print(json.dumps({"id": q["id"], "damage": pool.map(_fight, q["fights"], chunksize=max(1, len(q["fights"]) // (n * 4)))}), file=out, flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("ROYALE_RUNTIME", "unpinned-linux")
    raise SystemExit(main())
