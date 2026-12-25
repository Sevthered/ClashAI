"""Do two builds of the engine play the same game? Prints one digest of the FULL state (state_hash) sampled through random whole matches, dense boards and the logged boards, and the speed.
    ROYALE_RUNTIME=unpinned-linux PYTHON same_engine.py [MATCHES]        run with each build and compare the lines"""
import hashlib
import json
import random
import sys
import time

sys.path[:0] = [".", "research/2026-12-25-full-board"]
from pipeline.live import defence_sim as D  # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 40; A = D.Arena(); b, T = A.battle, D.TILE; names = [k for k in A.ids if not k.startswith(("Super", "RoyalRecruits_Chess", "SkeletonWarriors_Spooky", "MergeMaiden_", "GlobalClone", "GoblinPartyRocket", "WarmSpell"))]
h = hashlib.sha256(); t0 = time.perf_counter(); ticks = plays = 0
for m in range(n):                                    # whole matches: random decks of any cards, both sides playing whatever is taken, anywhere
    r = random.Random(m); decks = [[A.ids[c] for c in r.sample(names, 8)] for _ in (0, 1)]
    try: b.reset(m, decks, 1, 0, None, None, [])
    except ValueError: continue
    b.step([], 95); ticks += 95
    while ticks:
        c = [(s, r.randrange(4), int(r.uniform(.2, 17.8) * T), int((r.uniform(1, 21) if s == 0 else r.uniform(11, 31)) * T)) for s in (0, 1) if r.random() < .5]
        o = b.step(c, 10); plays += sum(q[1] == 0 for q in o); ticks += 10; h.update(b.state_hash().to_bytes(8, "little", signed=False))
        s = A.state()
        if json.loads(b.state_json())["game_over"]: break
w = time.perf_counter() - t0; print(f"matches  {h.hexdigest()[:24]}  {n} matches, {plays} plays, {ticks} ticks, {w / ticks * 1e6:.1f} us a tick (with the hashing)")
h = hashlib.sha256(); deck = [A.ids[c] for c in D.FILL[:8]]
for m in range(30):                                   # crowds: up to 120 bodies in one heap
    r = random.Random(1000 + m); foes = [(r.choice(("Skeleton", "Barbarian", "Bat", "Goblin_Stab", "SpearGoblin", "Recruit")), r.randrange(2), int(r.uniform(4, 14) * T), int(r.choice((r.uniform(8, 14), r.uniform(18, 24))) * T), -1, 10, 0) for _ in range(r.randrange(20, 120))]
    b.reset(m, [deck, deck], 0, 100, [10000, 10000], None, [], unit_spawns=foes)
    for _ in range(40): b.step([], 5); h.update(b.state_hash().to_bytes(8, "little", signed=False))
print("crowds  ", h.hexdigest()[:24])
import board_v_live as B  # noqa: E402
O = json.load(open("data/board_windows_6.json")); h = hashlib.sha256(); t0 = time.perf_counter()
for o in O: h.update(repr(A.fight(dict(B.fight(o), both=True))).encode()); h.update(b.state_hash().to_bytes(8, "little", signed=False))
print(f"boards   {h.hexdigest()[:24]}  {len(O)} logged boards, {(time.perf_counter() - t0) / len(O) * 1e3:.2f} ms each")
