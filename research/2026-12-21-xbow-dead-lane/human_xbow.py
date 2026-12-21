"""Human X-Bow placement after a proven dead enemy princess tower (IL_Replay_1115 actions, local).
A lane is 'down' for a player from their first troop/building play in the enemy half on it (pocket deploy)."""
import collections, glob
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
SPELLS = {"fireball", "zap", "the-log", "arrows", "rocket", "lightning", "poison", "earthquake", "giant-snowball",
          "barbarian-barrel", "goblin-barrel", "graveyard", "tornado", "freeze", "rage", "clone", "mirror", "void",
          "goblin-curse", "royal-delivery", "vines", "miner", "goblin-drill", "skeleton-barrel", "party-rocket"}
cols = ["replay_tag", "replay_tick_20hz", "side", "kind", "card_key", "grid_x", "grid_y"]
res = collections.Counter(); n = 0
for f in sorted(glob.glob("data/il_replay_1115/actions/*.parquet")):
    t = pq.read_table(f, columns=cols); t = t.filter(pc.equal(t["kind"], "play_card"))
    xb = pc.unique(t.filter(pc.equal(t["card_key"], "x-bow"))["replay_tag"])
    if len(xb) == 0: continue
    t = t.filter(pc.is_in(t["replay_tag"], value_set=xb)).to_pydict()
    by = collections.defaultdict(list)
    for i in range(len(t["replay_tag"])):
        by[(t["replay_tag"][i], t["side"][i])].append((t["replay_tick_20hz"][i], t["card_key"][i], t["grid_x"][i], t["grid_y"][i]))
    for (tag, side), acts in by.items():
        if not any(a[1] == "x-bow" for a in acts): continue
        n += 1; acts.sort(); dead = {}
        enemy_half = (lambda y: y >= 17) if side == "team" else (lambda y: y <= 14)
        for tick, c, x, y in acts:
            if x is None or y is None: continue
            lane = "L" if x < 9 else "R"
            if c == "x-bow" and dead:
                k = "pocket" if enemy_half(y) else ("own half SAME dead lane" if lane in dead else "own half OTHER lane")
                res[k + (" [both down]" if len(dead) == 2 else "")] += 1
            if c not in SPELLS and enemy_half(y) and lane not in dead:
                dead[lane] = tick
print("x-bow player-matches", n)
for k, v in res.most_common(): print(v, k)
