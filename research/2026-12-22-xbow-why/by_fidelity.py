"""Dead-lane X-Bows by how faithful the simulated replay was. usage: by_fidelity.py FID.json BAD.npy"""
import json, sys
import numpy as np
z = np.load("data/gen/xbow30_ft_ws80.npz", allow_pickle=True); V = json.loads(str(z["meta"]))["card_vocab"]
F, bad = json.load(open(sys.argv[1])), np.load(sys.argv[2]); tags = [str(t) for t in z["tags"]]
sc, xy, t, rep, side = z["sc"], z["y_xy"], z["tick"] / 20, z["rep"], z["side"]; al = sc[:, 64:70] > .5
xb = (z["y_gate"] == 1) & (z["y_card"] == V.index("x-bow")); ln = np.where(xy[:, 0] < .5, 0, 1); own = xy[:, 1] >= 15 / 32
same = np.array([F[g]["real"] == F[g]["sim"] for g in tags]); print("replays with the real crown count:", same.mean().round(3), "of", len(tags))
crowns = lambda g: (F[g]["real"]["0"], F[g]["real"]["1"])
print("right winner:", np.mean([np.sign(F[g]["real"]["0"] - F[g]["real"]["1"]) == np.sign(F[g]["sim"]["0"] - F[g]["sim"]["1"]) for g in tags]).round(3))
rmax = np.zeros(len(tags)); np.maximum.at(rmax, rep, t); rm = np.array([F[g]["real"] is not None for g in tags])
def lanes(m0):
    k = np.zeros(3, int)
    for i in (0, 1):
        m = m0 & ~al[:, 4 + i] & al[:, 5 - i]; s = ln == i
        k += [(m & s & own).sum(), (m & ~s & own).sum(), (m & s & ~own).sum()]
    n = max(1, k.sum()); return f"n {k.sum():4d}  dead {k[0] / n:.2f}  live {k[1] / n:.2f}  pocket {k[2] / n:.2f}"
ok = same[rep]; reg = rmax[rep] <= 183
print("crowns differ                         ", lanes(xb & ~ok)); print("crowns agree                          ", lanes(xb & ok))
print("crowns agree, row possible            ", lanes(xb & ok & ~bad)); 
for a, b in ((0, 60), (60, 120), (120, 180), (180, 400)): print(f"crowns agree & possible, {a}-{b} s", lanes(xb & ok & ~bad & (t >= a) & (t < b)))
big = np.array([[F[g]["real"][str(1 - s)] is not None and F[g]["real"][str(s)] >= 2 for s in (0, 1)] for g in tags])
print("agree, I took 2+ crowns (tower fell well before the end)", lanes(xb & ok & ~bad & big[rep, side]))
print("share of ALL play rows from replays with wrong crowns:", np.mean(~ok[z['y_gate'] == 1]).round(3))
