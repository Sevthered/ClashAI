"""Stricter truth: a match with plays after 3:00 was level at 3:00 (sudden death), so before its end the enemy lost at
most min(final crowns). Splits "enemy princess down" rows into impossible / possible / proven (pocket deploy earlier)."""
import json, sys
import numpy as np
z = np.load("data/gen/xbow30_ft_ws80.npz", allow_pickle=True); V = json.loads(str(z["meta"]))["card_vocab"]
sc, yc, xy, t, cr = z["sc"], z["y_card"], z["y_xy"], z["tick"] / 20, z["y_crowns"].astype(int)
al = sc[:, 64:70] > .5; play = z["y_gate"] == 1; xb = play & (yc == V.index("x-bow"))
key = z["rep"].astype(np.int64) * 2 + z["side"]; u, inv = np.unique(key, return_inverse=True)
tmax = np.zeros(len(u)); np.maximum.at(tmax, inv, t); rmax = np.zeros(z["rep"].max() + 1); np.maximum.at(rmax, z["rep"], t)
ot = rmax[z["rep"]] > 183; cap = np.where(ot & (cr.max(1) < 3), cr.min(1), cr[:, 0])
nd = (~al[:, 4:]).sum(1); down = nd > 0; bad = nd > cap
troop = play & ~np.isin(yc, [V.index("fireball"), V.index("the-log")]) & (xy[:, 1] < 14.5 / 32); ln = np.where(xy[:, 0] < .5, 0, 1)
fell = np.full((len(u), 2), np.inf)
for k, l, tt in zip(inv[troop], ln[troop], t[troop]): fell[k, l] = min(fell[k, l], tt)
print(f"rows with an enemy princess down: {down.sum()}; impossible: {(bad & down).sum()} = {(bad & down).sum() / down.sum():.3f}")
def lanes(m0):
    k = np.zeros(3, int)
    for i in (0, 1):
        m = m0 & ~al[:, 4 + i] & al[:, 5 - i]; same = ln == i; own = xy[:, 1] >= 15 / 32
        k += [(m & same & own).sum(), (m & ~same & own).sum(), (m & same & ~own).sum()]
    return k
proven = np.zeros(len(t), bool)
for i in (0, 1): proven |= (~al[:, 4 + i]) & al[:, 5 - i] & (t > fell[inv, i])
for nm, m in (("all, as trained", xb), ("impossible", xb & bad), ("possible", xb & ~bad), ("  of these, proven by an earlier pocket play", xb & ~bad & proven)):
    k = lanes(m); print(f"{nm:46s} n {k.sum():5d}  dead lane {k[0] / k.sum():.3f}  live lane {k[1] / k.sum():.3f}  pocket {k[2] / k.sum():.3f}")
nn = down | bad; print("sides with any impossible row:", len(np.unique(inv[bad])), "of", len(np.unique(inv[down])), "that ever show an enemy tower down;", len(u), "sides in all")
np.save(sys.argv[1], bad)
