"""Candidate online namers for enemy detections, and the scorer against official decks. Every namer sees only this and
earlier reads of the match. usage: namer.py SCORES_DIR RUN"""
import json, pickle, re, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from pipeline.live.perception import detector_units, game_data
GD = game_data(); nm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower().replace("the log", "log").replace("the_log", "log"))
CARDS = {nm(c): v for c, v in GD["cards"].items()}


def decks(run):
    """match index -> official opponent deck (battleTime = match END: first battle after the start)."""
    B = {}
    for l in open(ROOT / "data/live_logs/battlelog.jsonl"):
        d = json.loads(l)
        if d.get("opponent"): B[datetime.strptime(d["battleTime"], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc).timestamp()] = [nm(c["name"]) for c in d["opponent"][0]["cards"]]
    st = [json.loads(l)["time"] for l in open(ROOT / f"data/live_logs/auto{run}.jsonl") if '"match_start"' in l]
    return {i: B[min(t for t in B if t0 < t < t0 + 420)] for i, t0 in enumerate(st) if any(t0 < t < t0 + 420 for t in B)}


def units_of(deck, names):
    ok = set().union(*[set(CARDS[c].get("units") or []) for c in deck]); return np.array([n in ok for n in names])


class Namer:
    """Track-pooled scores x a prior learned from this match. track=False: each read alone; kappa=0: no deck prior.
    score(u) = beta * sum over the track of log(p_u + eps) + alpha * log(base + kappa-weighted evidence for u)."""

    def __init__(self, n, track=True, alpha=1.0, base=0.02, eps=0.02, decay=0.8, use=6, near=True, W=None, pop=None, prior_n=3.0, keep=None, bg=None, gamma=0.0, floor=None, sat=None):
        self.floor, self.sat = floor, sat
        self.keep, self.bg = keep, (gamma * np.log(bg + eps) if bg is not None else 0.0)
        self.n, self.track, self.alpha, self.base, self.eps, self.decay, self.use = n, track, alpha, base, eps, decay, use
        self.v = 6 if near else 5; self.tr, self.ev, self.W, self.prior_n = [], np.zeros(n), W, prior_n
        self.b0 = base if pop is None else base * pop / pop.mean()     # how common each unit is among opponents

    def step(self, t, det):
        """det: rows of cache_scores (enemy only) -> unit index per detection."""
        old, new, used, out = [x for x in self.tr if t - x["t"] <= 1.6], [], set(), []
        P = [np.asarray(d[self.v], np.float64) for d in det]
        cand = []
        for i, d in enumerate(det):
            for k, x in enumerate(old):
                q = np.hypot(d[2] - x["x"], d[3] - x["y"]); a = float(P[i] @ x["p"] / (np.linalg.norm(P[i]) * np.linalg.norm(x["p"]) + 1e-9))
                if q <= 1.0 + 2.0 * max(t - x["t"], 0.5): cand.append((q + 1.5 * (1 - a), i, k))
        link = {}
        for q, i, k in sorted(cand):
            if i not in link and k not in used: link[i] = k; used.add(k)
        prior = self.alpha * np.log(self.b0 + self.ev / max(self.ev.sum(), self.prior_n)) if self.alpha else 0.0
        if self.sat:                                               # seen often is no more "in the deck" than seen twice
            prior = self.alpha * np.log(self.b0 + self.ev / (self.ev + self.sat))
        if self.floor is not None:                                 # deck evidence outweighs a read by at most e^floor
            prior = np.maximum(prior, prior.max() - self.floor)
        for i, d in enumerate(det):
            L = np.log(P[i] + self.eps) - self.bg if self.W is None else self.W[0] @ np.log(P[i] + self.eps) + self.W[1]; x = old[link[i]] if self.track and i in link else None
            acc = L + (self.decay * x["acc"] if x else 0); s = acc + prior
            w = np.exp(s - s.max()); w /= w.sum(); u = int(np.argmax(s))
            if self.keep:                                           # a clear read is not overruled: (min score, min ratio)
                o = int(np.argmax(P[i]))
                if P[i][o] >= self.keep[0] and P[i][o] >= self.keep[1] * P[i][u]: u = o; w = np.eye(self.n)[o]
            out.append(u)
            seen = x["seen"] if x else 0                            # each track votes for the deck at most ``use`` reads
            if seen < self.use: self.ev += w * float(P[i].max()) / self.use
            new.append(dict(t=t, x=d[2], y=d[3], p=P[i], acc=acc, seen=seen + 1))
        self.tr = new + [x for k, x in enumerate(old) if k not in used]
        return out


def population(names, n, skip=()):
    """Share of battle-log opponents whose deck can make each unit (smoothed), without the decks in ``skip``."""
    c, k = np.full(n, 0.5), 1.0
    for l in open(ROOT / "data/live_logs/battlelog.jsonl"):
        d = json.loads(l)
        if d.get("opponent"):
            deck = [nm(x["name"]) for x in d["opponent"][0]["cards"]]
            if deck not in skip: c += units_of(deck, names[:n]); k += 1
    return c / k


def background(M):
    """Mean score of each unit where another unit is the detector's top name: names that score a little everywhere."""
    a, k = 0.0, 0
    for z in M.values():
        for r in z["rows"]:
            for d in r["e"]:
                v = d[6].astype(np.float64).copy(); v[int(np.argmax(v))] = np.nan; a = a + np.nan_to_num(v); k = k + ~np.isnan(v)
    return a / k


def fit(M, l2=3e-3, steps=300, eps=0.02):
    """Softmax regression on log scores, pulled toward "take the scores as they are": learns the detector's habitual
    confusions from the graded detections of the matches ``M``. -> (W, b)"""
    import torch
    X, y, w = [], [], []
    for z in M.values():
        for r, T in zip(z["rows"], z["T"]):
            for d, t in zip(r["e"], T):
                if t >= 0: X.append(np.log(d[6].astype(np.float32) + eps)); y.append(t)
    n = len(X[0]); y = np.array(y); cnt = np.bincount(y, minlength=n); w = 1 / np.sqrt(cnt[y]); w = w / w.sum()
    X, yt, wt = torch.tensor(np.array(X)), torch.tensor(y), torch.tensor(w, dtype=torch.float32)
    D, b = torch.zeros(n, n, requires_grad=True), torch.zeros(n, requires_grad=True); I = torch.eye(n)
    opt = torch.optim.LBFGS([D, b], max_iter=steps, history_size=20, line_search_fn="strong_wolfe")

    def f():
        opt.zero_grad(); lo = torch.nn.functional.cross_entropy(X @ (I + D).T + b, yt, reduction="none")
        v = (lo * wt).sum() + l2 * ((D ** 2).sum() + (b ** 2).sum()); v.backward(); return v
    opt.step(f)
    return (I + D).detach().numpy().astype(np.float64), b.detach().numpy().astype(np.float64)


def truth(rows, ok, eps=0.02):
    """Per read, per detection: the unit of the official deck that fits its whole track (past and future) best, or -1
    when nothing in the deck scores there (a fake)."""
    tid, acc, old, n = [], [], [], 0
    for r in rows:
        cur, used, c = [None] * len(r["e"]), set(), []
        P = [np.asarray(d[6], np.float64) for d in r["e"]]
        for i, d in enumerate(r["e"]):
            for k, x in enumerate(old):
                if r["host"] - x[0] <= 1.6:
                    q = np.hypot(d[2] - x[1], d[3] - x[2]); a = float((P[i] * ok) @ (x[3] * ok) / (np.linalg.norm(P[i] * ok) * np.linalg.norm(x[3] * ok) + 1e-9))
                    if q <= 1.0 + 2.0 * max(r["host"] - x[0], .5): c.append((q + 1.5 * (1 - a), i, k))
        for q, i, k in sorted(c):
            if cur[i] is None and k not in used: cur[i] = old[k][4]; used.add(k)
        keep = [x for k, x in enumerate(old) if k not in used and r["host"] - x[0] <= 1.6]
        for i, d in enumerate(r["e"]):
            if cur[i] is None: cur[i] = n; n += 1; acc.append([np.zeros(len(ok)), 0.0])
            acc[cur[i]][0] += np.log(P[i] + eps); acc[cur[i]][1] = max(acc[cur[i]][1], float((P[i] * ok).max()))
            keep.append((r["host"], d[2], d[3], P[i], cur[i]))
        old = keep; tid.append(cur)
    lab = [int(np.argmax(np.where(ok, a, -np.inf))) if m >= 0.08 else -1 for a, m in acc]
    return [[lab[t] for t in ts] for ts in tid]


def load(d, run):
    names, D, out = detector_units(), decks(run), {}
    for p in sorted(Path(d).glob(f"a{run}_m*.pkl"), key=lambda p: int(p.stem.split("_m")[1])):
        i = int(p.stem.split("_m")[1])
        if i not in D: continue
        rows = pickle.loads(p.read_bytes())
        for r in rows: r["e"] = [x for x in r["det"] if x[1] == 1]
        n = next(len(x[5]) for r in rows for x in r["e"]); ok = units_of(D[i], names[:n])
        out[p.stem] = dict(rows=rows, ok=ok, deck=D[i], T=truth(rows, ok), n=n)
    return names, out


def evaluate(M, make, names):
    """Per match counts: [right, graded, possible, all, same name as last read on a true pair, pairs]"""
    res = {}
    for m, z in M.items():
        nr, c = make(m), np.zeros(4); conf = Counter()
        for r, T in zip(z["rows"], z["T"]):
            got = [names.index(d[0]) for d in r["e"]] if nr is None else nr.step(r["host"], r["e"])
            for g, t in zip(got, T):
                c[2] += z["ok"][g]; c[3] += 1
                if t >= 0:
                    c[1] += 1; c[0] += g == t
                    conf[(names[t], names[g])] += 1
        res[m] = (c, conf)
    return res


def worst(res, k=10):
    return [x for x in sum((c for _, c in res.values()), Counter()).most_common(200) if x[0][0] != x[0][1]][:k]


def line(res):
    C = sum((c for _, c in res.values()), Counter()); tot, ok = Counter(), Counter()
    for (t, g), v in C.items(): tot[t] += v; ok[t] += v * (t == g)
    bal = np.mean([ok[t] / tot[t] for t in tot if tot[t] >= 15])         # so common Skeletons do not hide the rest
    a = np.array([c for c, _ in res.values()]); s = a.sum(0); return "right %.3f  per-unit mean %.3f  possible %.3f  (n %d, graded %.3f)" % (s[0] / s[1], bal, s[2] / s[3], s[3], s[1] / s[3])


if __name__ == "__main__":
    names, M = load(sys.argv[1], sys.argv[2]); print(len(M), "matches")
    for k, f in {"live now": lambda n: None, "track + deck": lambda m: Namer(M[m]["n"])}.items():
        r = evaluate(M, f, names); print(f"{k:14s}", line(r)); print("   worst:", worst(r))
