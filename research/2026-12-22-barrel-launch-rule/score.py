"""Rules against the eye-checked confirmations of auto24-27 (sheet.py). usage: score.py DETS.pkl gbno.pkl"""
import pickle, sys
import rules as R
D = pickle.load(open(sys.argv[1], "rb")); gb, no = pickle.load(open(sys.argv[2], "rb"))
REAL = {(24, 12), (24, 62), (24, 100), (24, 151), (24, 173), (25, 53), (26, 45), (26, 92), (26, 195), (27, 7), (27, 68), (27, 132), (27, 31), (27, 138), (27, 71)}   # by eye; run, s
def lr(ymax, win, thr=R.THR):
    def f(bw, t, found, seen):
        return thr if any(p[1] <= ymax and abs(p[0] - 359) <= 120 and t - t1 <= win for t1, p, _ in bw.dets) else R.PAIR_MIN_SCORE
    return f
rules = dict(R.RULES)
for y in (220, 240, 250, 280): rules[f"launch y<={y}"] = lr(y, 1.6)
for name, f in rules.items():
    real, false, miss = 0, [], set(REAL)
    for m in gb + no:
        q = [(r[0], r[1]) for r in m["rows"]]
        for t in R.run(f, q, D["dets"], lambda i: "goblin_barrel" in m["rows"][i][2]):
            k = [x for x in miss if x[0] == m["run"] and abs(x[1] - (t - q[0][0])) <= 3 and m in gb]
            if k: miss.discard(k[0]); real += 1
            else: false.append((m["run"], round(t - q[0][0])))
    lab = sum(any(L["land"] - 5 <= t <= L["land"] for t in R.run(f, L["frames"][ph::2], D["dets"])) for ph in (0, 1) for L in D["flights"])
    print(f"{name:40s} real {real}/15  false {len(false)}  labelled {lab}/102  missed {sorted(miss)}")
