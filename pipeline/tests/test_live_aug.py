"""pipeline.live_aug: training rows with the live reader's errors, at the intended rates."""
import torch

from pipeline import live_aug as L
from pipeline import vocab


def _batch(n=4000, enemies=2, mine=1, u=8, t=0.0):
    tok, mask = torch.zeros(n, u, 14), torch.zeros(n, u, dtype=torch.bool)
    k = enemies + mine
    mask[:, :k] = True
    tok[:, :k, L.CLS] = float(vocab.unit_id("knight"))
    tok[:, :enemies, L.ENEMY], tok[:, enemies:k, L.MINE] = 1.0, 1.0
    tok[:, :k, L.X] = torch.tensor([0.1, 0.9, 0.5][:k])
    tok[:, :k, L.Y], tok[:, :k, L.HP] = 0.5, 0.4
    sc = torch.zeros(n, 70)
    sc[:, 0], sc[:, 5] = t / 300, 0.5
    form = torch.full((n, 4), 2)
    return dict(tok=tok, mask=mask, sc=sc, past=torch.full((n, 3, 5), 2.0), hand_form=form, next_form=form[:, 0],
                deck_form=torch.full((n, 8), 1), form=form[:, 0], gate=torch.ones(n))


def _run(**k):
    b = _batch(**k)
    before = {a: v.clone() for a, v in b.items()}
    out = L.live_batch(b, torch.Generator().manual_seed(0))
    assert all(torch.equal(before[a], b[a]) for a in b)                    # the dataset's own tensors are not touched
    return b, out


def test_rates():
    _, o = _run()
    en, me = o["mask"] & (o["tok"][..., L.ENEMY] > .5), o["mask"] & (o["tok"][..., L.MINE] > .5)
    noisy = 1 - L.P_CLEAN
    want = 2 * (1 - noisy * (1 - L.RECALL * L.CROWD_REL[0][1])) + 2 * noisy * L.JUNK
    assert abs(en.sum(1).float().mean() - want) < 0.05
    assert abs(me.sum(1).float().mean() - (1 - noisy * L.OWN_MISS)) < 0.02
    knight = o["tok"][..., L.CLS] == vocab.unit_id("knight")
    assert 0.80 < (knight & en).sum() / en.sum() < 0.95 and (knight | ~me).all()
    assert (o["tok"][..., L.HP][o["mask"]] == 1).all() and (o["tok"][~o["mask"]] == 0).all()


def test_forms_move_together_and_only_heroes():
    b, o = _run()
    plain = o["form"] == 0
    assert abs(plain.float().mean() - L.P_BASE_FORM) < 0.03
    assert ((o["hand_form"] == 0).all(1) == plain).all() and ((o["past"][..., 1] == 0).all(1) == plain).all()
    assert torch.equal(o["deck_form"], b["deck_form"]) and torch.equal(o["past"][..., 2:], b["past"][..., 2:])


def test_opponent_elixir_reads_high_late():
    early, late = _run(t=60.0)[1]["sc"][:, 5] * 10, _run(t=200.0)[1]["sc"][:, 5] * 10
    assert abs(early.mean() - 5) < 0.1 and abs(late.mean() - 5 - L.OPP_LATE_BIAS / 2) < 0.1
    assert late.max() <= 10 and early.min() >= 0


def test_a_full_board_and_an_empty_one():
    _, o = _run(n=50, enemies=2, mine=1, u=3)
    assert o["tok"].shape == (50, 3, 14)
    _, o = _run(n=50, enemies=0, mine=0, u=4)
    assert not o["mask"].any()
