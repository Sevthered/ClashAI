"""Training rows as the LIVE reader would show them: a random part of every batch gets the reader's measured errors
(``train_gen --live-inputs``). The model trained on clean boards met them only live (reviews of 2026-12-22: 65% recall
alone costs 5 points of card top-1, wrong names 2; 36-43% of training units are damaged, live every unit reads full).

``live_batch(b, gen)`` on a ``GenRows`` batch (in my frame, before mirroring); every row:
* unit HP 1.0 (the live reader has none);
* opponent elixir with the counter's error: noise, and too high late (spells it never sees);
and all but ``P_CLEAN`` of the rows:
* enemies missed (``RECALL``, fewer in a crowd), wrongly named (``NAME``, the names the reader wrongly gave), moved by
  ``POS`` tiles, extra enemies beside real ones (``JUNK``); my own units missed at ``OWN_MISS``;
* ``P_BASE_FORM`` of rows: my hero cards as plain ones (98.5% of X-Bow players have the hero Knight; our account does not).
The rates are live_noise.CALIBRATED after the live agent's one-read hold and with the enemy namer on.
"""
from __future__ import annotations

import torch

from . import vocab
from .live_noise import CROWD_R, CROWD_REL, WRONG_NAMES, _troop_classes

P_CLEAN, RECALL, NAME, POS, JUNK, OWN_MISS, P_BASE_FORM = 0.25, 0.68, 0.12, 0.25, 0.065, 0.08, 0.3
OPP_SD, OPP_LATE_BIAS, LATE_S = 1.0, 2.0, 120.0
CLS, MINE, ENEMY, X, Y, HP, SPELL = 0, 1, 2, 4, 5, 6, 13
HERO = 2
FORMS = ("hand_form", "next_form", "deck_form", "form")


def live_batch(b: dict, gen: torch.Generator) -> dict:
    tok, mask, sc = b["tok"].clone(), b["mask"].clone(), b["sc"].clone()
    n, u, _ = tok.shape
    dev = tok.device
    rand = lambda *s: torch.rand(*s, generator=gen, device=dev)
    randn = lambda *s: torch.randn(*s, generator=gen, device=dev)
    tok[..., HP] = torch.where(mask, torch.ones_like(tok[..., HP]), tok[..., HP])
    t = sc[:, 0] * 300.0
    opp = sc[:, 5] * 10 + OPP_SD * randn(n) + (t > LATE_S) * OPP_LATE_BIAS * rand(n)
    sc[:, 5] = opp.clamp(0, 10) / 10
    noisy = (rand(n) >= P_CLEAN)[:, None]
    enemy = mask & (tok[..., ENEMY] > 0.5) & (tok[..., SPELL] < 0.5)
    mine = mask & (tok[..., MINE] > 0.5) & (tok[..., SPELL] < 0.5)
    xy = tok[..., [X, Y]] * torch.tensor([18.0, 32.0], device=dev)
    near = ((xy[:, :, None] - xy[:, None]).pow(2).sum(-1) <= CROWD_R ** 2) & enemy[:, None] & enemy[:, :, None]
    size = near.sum(-1)
    rel = torch.full_like(xy[..., 0], CROWD_REL[-1][1])
    for top, r in reversed(CROWD_REL[:-1]):
        rel = torch.where(size <= top, torch.full_like(rel, r), rel)
    miss = noisy & (enemy & (rand(n, u) >= (RECALL * rel).clamp(max=1.0)) | mine & (rand(n, u) < OWN_MISS))
    names = torch.tensor([vocab.unit_id(k) for k in WRONG_NAMES], device=dev)
    weights = torch.tensor([float(w) for w in WRONG_NAMES.values()], device=dev)
    wrong = names[torch.multinomial(weights, n * u, replacement=True, generator=gen)].view(n, u).to(tok.dtype)
    tok[..., CLS] = torch.where(noisy & enemy & (rand(n, u) < NAME), wrong, tok[..., CLS])
    tiles = torch.tensor([18.0, 32.0], device=dev)
    moved = (tok[..., [X, Y]] + POS * randn(n, u, 2) / tiles).clamp(0, 1)
    tok[..., [X, Y]] = torch.where((noisy & enemy)[..., None], moved, tok[..., [X, Y]])
    # extra enemies: copies of real ones (missed or not) as a random troop within ~1 tile, in the row's free places
    troops = torch.as_tensor(_troop_classes(), device=dev)
    extra = tok.clone()
    extra[..., CLS] = troops[torch.randint(len(troops), (n, u), generator=gen, device=dev)].to(tok.dtype)
    extra[..., [X, Y]] = (extra[..., [X, Y]] + randn(n, u, 2) / tiles).clamp(0, 1)
    add = noisy & enemy & (rand(n, u) < JUNK)
    both, keep = torch.cat([tok, extra], 1), torch.cat([mask & ~miss, add], 1)
    order = torch.argsort(keep.int(), dim=1, descending=True, stable=True)[:, :u]
    keep = torch.gather(keep, 1, order)
    tok = torch.gather(both, 1, order[..., None].expand(-1, -1, both.shape[-1])).masked_fill(~keep[..., None], 0.0)
    out = dict(b, tok=tok, mask=keep, sc=sc)
    plain = rand(n) < P_BASE_FORM
    for k in FORMS:
        f = b[k]
        out[k] = torch.where((f == HERO) & plain.view(-1, *[1] * (f.dim() - 1)), torch.zeros_like(f), f)
    past = b["past"].clone()
    past[..., 1] = torch.where((past[..., 1] == HERO) & plain[:, None], torch.zeros_like(past[..., 1]), past[..., 1])
    out["past"] = past
    return out


class LiveRows:
    """A ``GenRows`` view whose batches are ``live_batch``ed with a FIXED seed: validation on live-like inputs."""

    def __init__(self, rows, seed: int = 0):
        self.rows, self.idx, self.seed = rows, rows.idx, seed

    def batch(self, ids):
        b = self.rows.batch(ids)
        gen = torch.Generator(device=b["tok"].device)
        gen.manual_seed(self.seed + int(ids[0]))
        return live_batch(b, gen)
