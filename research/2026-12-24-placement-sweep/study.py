"""The study (owner, 2026-12-24): our deck at its real levels against five attacks, and the agent's real replies against the best tile.

    ROYALE_RUNTIME=unpinned-linux python study.py table OUT.json        # best tile per card, landing 1.2 s to 4.35 s after the enemy
    ROYALE_RUNTIME=unpinned-linux python study.py real ATTACKS.json OUT.json   # attacks.py's bridge attacks with no other enemy on the board

Left lane only (right-lane attacks are mirrored). Damage = what our three towers lose until the attack is dead, at most 40 s. No evolutions,
no elixir limit in ``table``. Landing = decision + LAG_S; scores average landings JIT ticks early / on time / late."""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sweep import S, Sim  # noqa: E402

LV = {"Knight": 12, "Archer": 11, "Tesla": 10, "Xbow": 11, "Skeletons": 9, "ElectroSpirit": 8, "Log": 11, "Fireball": 10}
COST = {"Knight": 3, "Archer": 3, "Tesla": 4, "Xbow": 6, "Skeletons": 1, "ElectroSpirit": 1, "Log": 2, "Fireball": 4}
ELV = {"HogRider": 11, "Princess": 10, "BattleRam": 10, "RoyalHogs": 10, "GoblinBarrel": 10}         # most common among 81 opponents
LIVE = {"knight": "Knight", "archers": "Archer", "tesla": "Tesla", "x_bow": "Xbow", "skeletons": "Skeletons",
        "electro_spirit": "ElectroSpirit", "the_log": "Log", "fireball": "Fireball"}
BODY = {"knight": "Knight", "archer": "Archer", "tesla": "Tesla", "x_bow": "Xbow", "skeleton": "Skeletons", "electro_spirit": "ElectroSpirit"}
SPOTS = [("HogRider", 1, 17), ("HogRider", 3, 17), ("Princess", 3, 17), ("BattleRam", 3, 17), ("RoyalHogs", 4, 17), ("GoblinBarrel", 3, 6)]
LAG_S, JIT = 1.8, 6        # fitted on 37 clean live attacks (lag_check.py): rank correlation 0.32 at 1.2 s, 0.64 at 1.8 s, flat to 2.4
DECK = list(LV)
c = lambda v: int((v + .5) * S)


class Fight(Sim):
    """Our real deck in hand order DECK[:4] cannot hold 8 cards, so the wanted cards go first."""

    def __init__(self, enemy, at, cards, spawns=()):
        super().__init__(enemy, (at[0] + .5, at[1] + .5), cards)
        import msgspec
        from royalegym.protocol import SpawnSpec
        order = list(cards) + [k for k in DECK if k not in cards]
        ed = self.setup.decks[1]
        self.setup = msgspec.structs.replace(self.setup, decks=[[self.ids[k] for k in order], ed], levels=[[LV[k] for k in order], [ELV[enemy]] * 8],
                                             tower_levels=[9, 11])
        self.dropped = 0
        for k, x, y in spawns:                  # one by one: a misread unit the engine refuses (on water, in a tower) is left out
            y = (14.4 if y < 16 else 17.6) if 14.9 < y < 17.1 else y
            more = msgspec.structs.replace(self.setup, spawns=[*self.setup.spawns, SpawnSpec(0, self.ids[k], int(x * S), int(y * S))])
            try:
                self.e.reset(0, more); self.setup = more
            except ValueError:
                self.dropped += 1

    def lost(self, full):
        hp, _ = self.run(max_ticks=800, chunk=20)
        return sum(full) - sum(hp)


def tiles(card):
    rows = range(1, 22) if card == "Fireball" else range(1, 15)
    return [(x, y) for y in rows for x in range(0, 11)]


_F = {}


def fight(enemy, at, cards, spawns=()):
    k = (enemy, tuple(at), tuple(cards), tuple(map(tuple, spawns)))
    if k not in _F:
        _F.clear(); _F[k] = Fight(enemy, at, cards, spawns)
    return _F[k]


def placed(f, slot, xy, card):
    """Play it; None when refused or when the engine moved it (the tile is then another tile's row)."""
    r = f.e.step([f.Cmd(0, slot, c(xy[0]), c(xy[1]))], 0)[0]
    return r.status == 0 and (card in ("Tesla", "Xbow", "Fireball", "Log") or (r.x, r.y) == (c(xy[0]), c(xy[1])))


def table_job(j):
    enemy, x, y, card, t = j
    f = fight(enemy, (x, y), [card]); f.start(); full = f.hp()
    f.e.step([], t); b = f.e.save_state(); out = []
    for xy in tiles(card):
        f.e.load_state(b)
        if placed(f, 0, xy, card): out.append((xy[0], xy[1], f.lost(full)))
    return j, out


def replies(f, full, plays, shift):
    """Damage with the agent's own plays, each LAG_S after its decision (+ shift ticks)."""
    f.start(); now = 0; done = 0
    for slot, p in enumerate(plays):
        t = max(now, round((p["dt"] + LAG_S) * 20) + shift)
        f.e.step([], t - now); now = t
        r = f.e.step([f.Cmd(0, slot, int(p["x"] * S), int(p["y"] * S))], 0)[0]
        done += r.status == 0
    return f.lost(full), done


def real_job(j):
    i, o, what = j
    flip = o["x"] > 9
    m = lambda x: 18 - x if flip else x
    ex = min(max(int(m(o["x"])), 1), 16)   # the corner tiles take no cards
    at = (ex, 17)
    sp = [(BODY[n], min(max(m(x), .6), 17.4), min(max(y, .6), 31)) for n, x, y in o["own"] if n in BODY]
    plays, seen = [], set()
    for p in o["plays"]:
        if p["ok"] and p["card"] in LIVE and LIVE[p["card"]] not in seen and len(plays) < 4:
            seen.add(LIVE[p["card"]]); plays.append(dict(p, c=LIVE[p["card"]], x=min(max(m(p["x"]), .1), 17.9)))      # as tapped: 15 Teslas v Hog 613 in the sim, 626 live; one tile left > 1300
    kind, card = what
    if kind == "fixed":
        f = fight(o["card"], at, [p["c"] for p in plays] or ["Knight"], sp); f.start(); full = f.hp()
        none = f.lost(full)
        a = [replies(f, full, plays, s) for s in (-JIT, 0, JIT)] if plays else []
        one = [replies(f, full, plays[:1], s) for s in (-JIT, 0, JIT)] if plays else []
        return i, what, dict(none=none, own=len(sp), dropped=f.dropped, actual=[v[0] for v in a], actual_ok=a[1][1] if a else 0, n_plays=len(plays),
                             first=[v[0] for v in one], first_card=plays[0]["c"] if plays else None,
                             first_xy=[plays[0]["x"], plays[0]["y"]] if plays else None, cost=sum(COST[p["c"]] for p in plays))
    land = round(((plays[0]["dt"] if plays else .5) + LAG_S) * 20)
    f = fight(o["card"], at, [card], sp); acc = {}
    for s in (-JIT, 0, JIT):
        f.start(); full = f.hp(); f.e.step([], max(0, land + s)); b = f.e.save_state()
        for xy in tiles(card):
            f.e.load_state(b)
            if placed(f, 0, xy, card): acc.setdefault(xy, []).append(f.lost(full))
    best = sorted((sum(v) / 3, k) for k, v in acc.items() if len(v) == 3)
    return i, what, dict(card=card, best=best[0], n_as_good=sum(v[0] <= best[0][0] + 50 for v in best)) if best else None


def main():
    t0 = time.time(); w = 12 if sys.argv[1] == "real" else 6
    if sys.argv[1] == "table":
        jobs = [(e, x, y, k, t) for e, x, y in SPOTS for k in DECK for t in range(24, 24 + 3 * 22, 3)]
        with mp.Pool(w) as p: rows = p.map(table_job, jobs, chunksize=4)
        base = {}
        for e, x, y in SPOTS:
            f = Fight(e, (x, y), ["Knight"]); f.start(); full = f.hp(); base[f"{e}@{x},{y}"] = f.lost(full)
        json.dump(dict(base=base, rows=rows), open(sys.argv[2], "w"))
    else:
        A = [o for o in json.load(open(sys.argv[2])) if o["card"] != "GoblinBarrel" and not o["others"] and 16.4 <= o["y"] <= 18.7]
        jobs = []
        for i, o in enumerate(A):
            jobs.append((i, o, ("fixed", None)))
            dt = next((p["dt"] for p in o["plays"] if p["ok"]), .5)
            have = (o["elixir"] if o["elixir"] is not None else 5) + (dt + LAG_S - 1.1) / 2.8
            first = next((LIVE.get(p["card"]) for p in o["plays"] if p["ok"]), None)
            cards = {LIVE[h] for h in o["hand"] if h in LIVE and COST[LIVE[h]] <= have} | ({first} if first else set())
            if len(sys.argv) < 5: jobs += [(i, o, ("best", k)) for k in sorted(cards)]      # a 4th argument: the agent's replies only
        print(len(A), "attacks", len(jobs), "jobs", flush=True)
        with mp.Pool(w) as p: rows = list(p.imap_unordered(real_job, jobs, chunksize=1))
        json.dump(dict(attacks=A, rows=rows), open(sys.argv[3], "w"))
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
