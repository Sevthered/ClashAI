"""train_gen --finetune-from checks (offline: no dataset, no GPU)."""
from argparse import Namespace

import pytest

torch = pytest.importorskip("torch")

from pipeline.train_gen import finetune_init  # noqa: E402

VOCAB = ["<pad>", "knight", "tesla", "x-bow"]


def _ckpt(**over):
    st = {"gen": True, "card_vocab": list(VOCAB), "model": {"w": torch.zeros(1)},
          "args": {"d": 256, "layers": 6, "d_c": 64, "feature_version": 1, "cue_data": None}}
    st.update(over)
    return st


def _args(**over):
    a = Namespace(d=128, layers=4, d_c=32, feature_version=1, cue_data=None)
    for k, v in over.items():
        setattr(a, k, v)
    return a


def test_takes_the_checkpoint_shape_and_weights():
    a = _args()
    state = finetune_init(_ckpt(), a, VOCAB)
    assert (a.d, a.layers, a.d_c) == (256, 6, 64)
    assert set(state) == {"w"}


def test_refuses_another_card_vocab():
    with pytest.raises(ValueError, match="card_vocab"):
        finetune_init(_ckpt(), _args(), ["<pad>", "knight", "x-bow", "tesla"])


def test_refuses_non_generalist_and_variants():
    with pytest.raises(ValueError, match="generalist"):
        finetune_init(_ckpt(gen=False), _args(), VOCAB)
    with pytest.raises(ValueError, match="plain GenModel"):
        finetune_init(_ckpt(memory="v1"), _args(), VOCAB)
    with pytest.raises(ValueError, match="feature_version"):
        finetune_init(_ckpt(), _args(feature_version=3), VOCAB)
