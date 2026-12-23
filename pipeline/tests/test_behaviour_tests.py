"""pipeline.behaviour_tests on a stand-in model that knows, or does not know, which tower fell."""
import numpy as np
import torch

from pipeline import behaviour_tests as BT
from pipeline.model_v3 import GRID_X, GRID_Y, cell_label


class Stand(torch.nn.Module):
    def __init__(self, right: bool):
        super().__init__()
        self.right = right

    def forward(self, b, card=None, form=None):
        n = len(b["gate"])
        dead_r = b["sc"][:, 69] <= 0.5
        x = torch.where(dead_r == self.right, 0.8, 0.2)
        cell = torch.zeros(n, GRID_X * GRID_Y)
        cell[torch.arange(n), cell_label(torch.stack([x, torch.full((n,), 0.4)], 1), "floor")] = 5.0
        return {"gate": b["sc"][:, 3] * 4 - 2, "card": torch.zeros(n, 4), "cell": cell}


def _data(n=60):
    sc = np.ones((n, 70), np.float32) * 0.5
    sc[:, 64:70] = 1
    right = np.arange(n) % 2 == 0
    sc[right, 69], sc[~right, 68] = 0, 0
    ident = lambda *s: np.ones((n, *s), np.int16)
    return dict(tok=np.zeros((0, 14), np.float32), off=np.zeros(n + 1, np.int64), sc=sc, split=np.ones(n, np.int8),
                y_gate=(np.arange(n) % 3 > 0).astype(np.int8), y_card=ident(), y_wait_card=ident(), y_hand_pos=np.zeros(n, np.int8),
                y_xy=np.stack([np.where(right, 0.8, 0.2), np.full(n, 0.4)], 1).astype(np.float32),
                y_crowns=np.zeros((n, 2), np.int8), past=np.zeros((n, 3, 5), np.float32), hand_card=ident(4), hand_form=ident(4),
                next_card=ident(), next_form=ident(), deck_card=ident(8), deck_form=ident(8), tick=np.zeros(n, np.int32),
                side=np.zeros(n, np.int8), rep=np.zeros(n, np.int32)), {"card_vocab": ["<pad>", "knight"]}


def test_the_pocket_and_swap_tests_tell_the_two_apart():
    arrs, meta = _data()
    good, bad = (BT.tests(Stand(r), arrs, meta, n=100) for r in (True, False))
    assert good["pocket_wrong"] == 0 and good["swap_moved"] == 1 and "pocket_wrong" not in good["failed"]
    assert bad["pocket_wrong"] == 1 and bad["swap_moved"] == 0 and {"pocket_wrong", "swap_moved"} <= set(bad["failed"])
    assert good["elixir_drop"] == 0 and good["elixir_curve"] == sorted(good["elixir_curve"])
