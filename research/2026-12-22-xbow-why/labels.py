"""What do the training rows teach about X-Bow lanes when one enemy princess tower is down? (data/gen/xbow30_ft_ws80.npz)"""
import json
import numpy as np
z = np.load("data/gen/xbow30_ft_ws80.npz", allow_pickle=True); meta = json.loads(str(z["meta"])); V = meta["card_vocab"]
sc, yc, xy, split, t = z["sc"], z["y_card"], z["y_xy"], z["split"], z["tick"] / 20
XB = V.index("x-bow"); al = sc[:, 64:70] > .5; hp = sc[:, 52:58]
play = z["y_gate"] == 1; xb = play & (yc == XB)
print("vocab id", XB, "play rows", play.sum(), "X-Bow rows", xb.sum(), "| any enemy princess down: plays", (play & ~al[:, 4:].all(1)).sum(), "X-Bows", (xb & ~al[:, 4:].all(1)).sum())
def region(x, y, dead):
    same = (x < .5) == (dead == "L")
    return np.where(y >= 15 / 32, np.where(same, "own half, dead lane", "own half, live lane"), np.where(same, "pocket", "enemy half, live lane"))
R = []
for d, i, j in (("L", 4, 5), ("R", 5, 4)):
    m = xb & ~al[:, i] & al[:, j]; r = region(xy[m, 0], xy[m, 1], d); R += list(r)
    print("dead", d, m.sum(), {k: round(float(np.mean(r == k)), 3) for k in np.unique(r)})
R = np.array(R); print("ALL", len(R), {k: round(float(np.mean(R == k)), 3) for k in np.unique(R)})
m0 = xb & al[:, 4] & al[:, 5]; lo = np.where(hp[:, 4] < hp[:, 5], "L", "R"); diff = np.abs(hp[:, 4] - hp[:, 5])
for a, b in ((.05, .2), (.2, .5), (.5, 1)):
    m = m0 & (diff > a) & (diff <= b); print(f"both up, hp gap {a}-{b}: n {m.sum()}, X-Bow on the weaker tower's lane {np.mean((xy[m, 0] < .5) == (lo[m] == 'L')):.3f}")
print("impossible rows: X-Bow in the enemy half with BOTH enemy princesses up in the row:", (m0 & (xy[:, 1] < 15 / 32)).sum(), "| in the pocket of a tower the row says is up:", sum(int((xb & al[:, i] & ~al[:, j] & (xy[:, 1] < 15 / 32) & ((xy[:, 0] < .5) == (i == 4))).sum()) for i, j in ((4, 5), (5, 4))))
for k in ("play",):                              # any troop / building deployed in the enemy half proves that tower fell in the REAL match
    troop = play & ~np.isin(yc, [V.index(c) for c in ("fireball", "the-log")]) & (xy[:, 1] < 14.5 / 32)
    side = np.where(xy[:, 0] < .5, 4, 5); up = al[np.arange(len(al)), side]
    print("troop deployed past the river (tower really down):", troop.sum(), "| row says that tower is still UP:", (troop & up).sum(), f"= {np.mean(up[troop]):.3f}")
# per replay-side: first proven real fall vs first fall in the rows
rep, sd = z["rep"], z["side"]; late, never, early = [], 0, []
key = rep.astype(np.int64) * 2 + sd; order = np.lexsort((t, key)); kk = key[order]; cut = np.r_[0, np.where(np.diff(kk))[0] + 1, len(kk)]
same = tot = 0; post = {"own half, dead lane": 0, "own half, live lane": 0, "pocket": 0, "enemy half, live lane": 0}
for a, b in zip(cut[:-1], cut[1:]):
    ix = order[a:b]
    for lane, i in (("L", 4), ("R", 5)):
        pr = [n for n in ix if troop[n] and side[n] == i]
        if not pr: continue
        t_real = t[pr[0]]; dn = [t[n] for n in ix if not al[n, i]]
        if not dn: never += 1
        else: late.append(dn[0] - t_real)
        for n in ix:
            if xb[n] and t[n] > t_real and al[n, 9 - i]:
                post[str(region(xy[n:n + 1, 0], xy[n:n + 1, 1], lane)[0])] += 1
late = np.array(late); s = sum(post.values())
print("towers proven down by a pocket deploy:", len(late) + never, "| never down in the rows:", never, "| rows fall AFTER the proof:", (late > .5).sum())
print("X-Bows after a PROVEN fall:", s, {k: round(v / max(s, 1), 3) for k, v in post.items()})
