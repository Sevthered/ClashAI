"""Rows that say an enemy princess tower is down, against the match's final crowns and against time to the match end."""
import json
import numpy as np
z = np.load("data/gen/xbow30_ft_ws80.npz", allow_pickle=True); V = json.loads(str(z["meta"]))["card_vocab"]
sc, yc, xy, t, cr = z["sc"], z["y_card"], z["y_xy"], z["tick"] / 20, z["y_crowns"]
al = sc[:, 64:70] > .5; xb = (z["y_gate"] == 1) & (yc == V.index("x-bow"))
key = z["rep"].astype(np.int64) * 2 + z["side"]
_, first = np.unique(key, return_index=True); print("sides", len(first), "final crowns (mine, theirs) counts", {str(tuple(map(int, c))): int(n) for c, n in zip(*np.unique(cr[first], axis=0, return_counts=True))})
nd = (~al[:, 4:]).sum(1); md = (~al[:, 1:3]).sum(1)
for nm, down, col in (("enemy", nd, 0), ("my", md, 1)):
    m = down > 0
    print(f"{nm} towers: rows with one or more down {m.sum()} | impossible (more down than final crowns col{col}): {(down > cr[:, col]).sum()} = {np.mean((down > cr[:, col])[m]):.3f}")
for nm, sel in (("consistent with crowns", nd <= cr[:, 0]), ("IMPOSSIBLE (tower never fell)", nd > cr[:, 0])):
    k = {"dead lane": 0, "live lane": 0, "pocket": 0}
    for i, lane in ((4, True), (5, False)):
        m = xb & ~al[:, i] & al[:, 9 - i] & sel; same = (xy[:, 0] < .5) == lane; own = xy[:, 1] >= 15 / 32
        k["dead lane"] += int((m & same & own).sum()); k["live lane"] += int((m & ~same & own).sum()); k["pocket"] += int((m & same & ~own).sum())
    s = sum(k.values()); print(f"{nm:32s} X-Bows {s}", {a: round(b / max(s, 1), 3) for a, b in k.items()})
