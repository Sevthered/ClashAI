"""Does the live model copy its training rows? Its X-Bow cells on the human X-Bow rows with one enemy princess down.
usage: model_on_rows.py BAD.npy CKPT ..."""
import json, sys
import numpy as np, torch
sys.path.insert(0, ".")
from pipeline import e1_eval as E
from pipeline.model_v3 import cell_xy
z = np.load("data/gen/xbow30_ft_ws80.npz", allow_pickle=True); V = json.loads(str(z["meta"]))["card_vocab"]; XB = V.index("x-bow")
Z = {k: z[k] for k in ("sc", "tok", "off", "past", "hand_card", "hand_form", "next_card", "next_form", "deck_card", "deck_form", "y_card", "y_gate", "y_xy", "split")}
al = Z["sc"][:, 64:70] > .5; bad = np.load(sys.argv[1]); xb = (Z["y_gate"] == 1) & (Z["y_card"] == XB)
one = xb & (al[:, 4] != al[:, 5]); both = xb & al[:, 4] & al[:, 5]
rng = np.random.default_rng(0)


def row(i, sc=None):
    tok = np.zeros((E.MAX_U, 14), np.float32); a, b = Z["off"][i], Z["off"][i + 1]; n = min(b - a, E.MAX_U); tok[:n] = Z["tok"][a:a + n]
    mask = np.zeros(E.MAX_U, bool); mask[:n] = True
    r = dict(tok=tok, mask=mask, sc=(Z["sc"][i] if sc is None else sc).astype(np.float32), past=Z["past"][i])
    r.update({k: np.asarray(Z[k][i]).astype(np.int64) for k in ("hand_card", "hand_form", "next_card", "next_form", "deck_card", "deck_form")}); return r


def cells(pol, rows, forms):
    out = []
    with torch.no_grad():
        for a in range(0, len(rows), 128):
            R = rows[a:a + 128]; b = {k: torch.from_numpy(np.stack([r[k] for r in R])) for k in E.gen_row_keys(pol.model) if k in R[0]}
            enc = pol.model.encode_gen(b); n = len(R)
            lg = pol.model.cell_logits_gen(enc, torch.full((n,), XB), torch.from_numpy(forms[a:a + 128].astype(np.int64)))
            out.append(torch.softmax(lg.float(), -1).numpy())
    return np.concatenate(out)


for ck in sys.argv[2:]:
    pol, info = E.load_policy(ck); grid = info["grid"]; P = None
    print("\n==", ck, grid)
    def report(nm, m, flip=False):
        ix = np.where(m)[0]
        forms = np.array([Z["hand_form"][i][list(Z["hand_card"][i]).index(XB)] if XB in Z["hand_card"][i] else 0 for i in ix])
        scs = [None] * len(ix)
        if flip:                                           # same board, dead and standing enemy princess swapped
            scs = []
            for i in ix:
                s = Z["sc"][i].copy()
                for o in (52, 58, 64): s[[o + 4, o + 5]] = s[[o + 5, o + 4]]
                scs.append(s)
        p = cells(pol, [row(i, s) for i, s in zip(ix, scs)], forms)
        xy = np.array([cell_xy(c, grid) for c in range(p.shape[1])]) * [18, 32]; own, left = xy[:, 1] >= 15, xy[:, 0] < 9
        dead_left = ~al[ix, 4] if not flip else al[ix, 4]
        same = np.where(dead_left[:, None], left[None], ~left[None]); mass = lambda k: (p * k).sum(1).mean(); top = p.argmax(1); q = np.arange(len(ix))
        s, o = same[q, top], own[top]; h = Z["y_xy"][ix]; hs = (h[:, 0] < .5) == dead_left; ho = h[:, 1] >= 15 / 32
        print(f"{nm:44s} n {len(ix):4d} | human dead/live/pocket {np.mean(hs & ho):.2f} {np.mean(~hs & ho):.2f} {np.mean(hs & ~ho):.2f} | model top cell {np.mean(s & o):.2f} {np.mean(~s & o):.2f} {np.mean(s & ~o):.2f} | mass {mass(same & own):.2f} {mass(~same & own):.2f} {mass(same & ~own):.2f}")
    report("one tower down, all rows", one); report("  held-out replays only", one & (Z["split"] == 1))
    report("  impossible rows", one & bad); report("  possible rows", one & ~bad)
    report("  tower flags swapped (counterfactual)", one, flip=True)
