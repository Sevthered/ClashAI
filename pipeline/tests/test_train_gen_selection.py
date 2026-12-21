"""train_gen checkpoint selection and the --finetune-from split guard, on toy rows (CPU, tiny model).

1. a fine-tune keeps its starting generalist unless an epoch beats it on the selection metric;
2. ``--select cell_gate`` (opt-in) = mean of val cell_tile_top1 and v3val gate_bal_acc; default ``cell`` unchanged;
3. ``finetune_init`` refuses a dataset whose validation split rule (val_pct, the v3val tag set) differs from the
   parent checkpoint's dataset, unless ``--allow-split-mismatch``.
"""
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pipeline import eval_gen as EG  # noqa: E402
from pipeline import train_gen as TG  # noqa: E402
from pipeline.tests.test_model_gen import toy  # noqa: E402

VOCAB = ["<pad>"] + [f"c{i}" for i in range(1, 9)]
SPLIT = {"val_pct": 10, "v3val_npz": "/box/icebow/data/pipeline/s1_dataset.npz", "v3val_tags": 3,
         "v3val_tags_sha256": "aa"}
TINY = ["--grid", "lattice", "--d", "32", "--layers", "1", "--d-c", "8", "--bs", "32", "--val-sample", "50"]


def _write(tmp: Path, name: str = "toy.npz", **meta_over) -> Path:
    meta = {"card_vocab": VOCAB, "grid": "lattice", **SPLIT, **meta_over}
    p = tmp / name
    np.savez(p, meta=json.dumps(meta), tags=np.asarray(["t"]), **toy()["gen"])
    p.with_suffix(".json").write_text(json.dumps(meta))
    return p


def _parent(tmp: Path) -> Path:
    data = _write(tmp)
    with mock.patch("torch.cuda.is_available", return_value=False):
        TG.main(["--data", str(data), "--epochs", "1", "--out-dir", str(tmp / "parent"), *TINY])
    return tmp / "parent" / "gen_s0.pt"


def _scripted(stages):
    """Wrap eval_gen.evaluate: call pair k (val, then v3val) gets stages[k] = (cell_tile_top1, gate_bal_acc)
    on its val / v3val result; calls past the script (the train subset) are real."""
    calls = {"n": 0}

    def ev(model, rows, *a, **k):
        r = EG.evaluate(model, rows, *a, **k)
        i, calls["n"] = calls["n"], calls["n"] + 1
        if i // 2 < len(stages):
            cell, gate = stages[i // 2]
            if i % 2 == 0:
                r["cell_tile_top1"] = cell
            else:
                r["gate_bal_acc"] = gate
        return r
    return ev


def _finetune(tmp: Path, parent: Path, stages, *extra, out="ft"):
    data = _write(tmp, "ft.npz")
    with mock.patch("torch.cuda.is_available", return_value=False), \
            mock.patch.object(TG, "evaluate", _scripted(stages)):
        TG.main(["--data", str(data), "--finetune-from", str(parent), "--epochs", "2", "--lr", "0.05",
                 "--out-dir", str(tmp / out), *TINY, *extra])
    return torch.load(tmp / out / "gen_s0.pt", weights_only=False), json.loads((tmp / out / "final_gen_s0.json").read_text())


def _same(sd0, sd1):
    return all(torch.equal(sd0[k], sd1[k]) for k in sd0)


# 1 ------------------------------------------------------------------------------------------------------------------
def test_finetune_keeps_the_start_when_no_epoch_beats_it(tmp_path, capsys):
    parent = _parent(tmp_path)
    st0 = torch.load(parent, weights_only=False)
    capsys.readouterr()
    st, final = _finetune(tmp_path, parent, [(0.9, 0.5), (0.2, 0.5), (0.3, 0.5)])
    assert st["epoch"] == 0
    assert _same(st0["model"], st["model"])                     # the saved checkpoint IS the starting weights
    assert final["best_val"]["epoch"] == 0
    out = capsys.readouterr().out
    fin = json.loads([ln for ln in out.splitlines() if '"FINAL"' in ln][-1])
    assert fin["epoch"] == 0 and fin["kept_start"] is True


def test_finetune_saves_an_epoch_that_beats_the_start(tmp_path):
    parent = _parent(tmp_path)
    st0 = torch.load(parent, weights_only=False)
    st, final = _finetune(tmp_path, parent, [(0.5, 0.5), (0.4, 0.5), (0.6, 0.5)])
    assert st["epoch"] == 2 and final["best_val"]["epoch"] == 2
    assert not _same(st0["model"], st["model"])


# 2 ------------------------------------------------------------------------------------------------------------------
def test_select_score():
    ev = {"cell_tile_top1": 0.2, "gate_bal_acc": 0.9, "v3val": {"gate_bal_acc": 0.6}}
    assert TG.select_score(ev, "cell") == 0.2
    assert TG.select_score(ev, "cell_gate") == pytest.approx(0.4)
    # an empty v3val instrument ({"rows": 0}): the all-deck val gate stands in
    assert TG.select_score(dict(ev, v3val={"rows": 0}), "cell_gate") == pytest.approx(0.55)


def test_select_default_is_cell_and_cell_gate_is_opt_in(tmp_path):
    parent = _parent(tmp_path)
    # epoch 1: better cell, epoch 2: better cell + gate mean
    stages = [(0.1, 0.1), (0.5, 0.2), (0.4, 0.9)]
    st, _ = _finetune(tmp_path, parent, stages, out="ft_cell")
    assert st["epoch"] == 1 and st["args"]["select"] == "cell"
    st, final = _finetune(tmp_path, parent, stages, "--select", "cell_gate", out="ft_gate")
    assert st["epoch"] == 2 and final["best_val"]["select_score"] == pytest.approx(0.65)


def test_select_refuses_unknown_mode():
    with pytest.raises(SystemExit):
        TG.main(["--data", "x.npz", "--out-dir", "o", "--select", "cell_tile_top1"])


# 3 ------------------------------------------------------------------------------------------------------------------
def _ckpt(**over):
    st = {"gen": True, "card_vocab": list(VOCAB), "model": {"w": torch.zeros(1)},
          "args": {"d": 256, "layers": 6, "d_c": 64, "feature_version": 1, "cue_data": None}}
    st.update(over)
    return st


def _args(**over):
    a = Namespace(d=128, layers=4, d_c=32, feature_version=1, cue_data=None, allow_split_mismatch=False)
    for k, v in over.items():
        setattr(a, k, v)
    return a


def test_split_rule_reads_what_decides_the_split():
    r = TG.split_rule(SPLIT)
    assert r == {"val_pct": 10, "v3val_tags": 3, "v3val_tags_sha256": "aa"}
    old = TG.split_rule({"val_pct": 10, "v3val_npz": "/x/s1_dataset.npz", "v3val_tags": 3})
    assert old == {"val_pct": 10, "v3val_tags": 3, "v3val_npz": "s1_dataset.npz"}


def test_tags_digest_is_order_free():
    from pipeline.dataset_gen import tags_digest
    assert tags_digest({"b", "a"}) == tags_digest(["a", "b"]) != tags_digest(["a"])


def test_refuses_a_different_split_rule():
    st = _ckpt(data_meta={"split": TG.split_rule(SPLIT)})
    finetune_meta = dict(SPLIT)
    TG.finetune_init(st, _args(), VOCAB, finetune_meta)                       # same rule: fine
    for over in ({"val_pct": 15}, {"v3val_tags": 0}, {"v3val_tags_sha256": "bb"}):
        with pytest.raises(ValueError, match="allow-split-mismatch"):
            TG.finetune_init(_ckpt(data_meta={"split": TG.split_rule(SPLIT)}), _args(), VOCAB, dict(SPLIT, **over))


def test_override_flag_warns_instead(capsys):
    st = _ckpt(data_meta={"split": TG.split_rule(SPLIT)})
    TG.finetune_init(st, _args(allow_split_mismatch=True), VOCAB, dict(SPLIT, val_pct=15))
    assert "split" in capsys.readouterr().out


def test_old_checkpoint_falls_back_to_its_dataset_file(tmp_path):
    data = _write(tmp_path, "parent.npz", val_pct=15)
    st = _ckpt(args=dict(_ckpt()["args"], data=str(data)))
    with pytest.raises(ValueError, match="val_pct"):
        TG.finetune_init(st, _args(), VOCAB, dict(SPLIT))
    data.with_suffix(".json").unlink()                                       # the npz's own meta is read too
    with pytest.raises(ValueError, match="val_pct"):
        TG.finetune_init(_ckpt(args=dict(_ckpt()["args"], data=str(data))), _args(), VOCAB, dict(SPLIT))


def test_nothing_recorded_warns(capsys):
    TG.finetune_init(_ckpt(), _args(), VOCAB, dict(SPLIT))
    assert "split" in capsys.readouterr().out
    TG.finetune_init(_ckpt(args=dict(_ckpt()["args"], data="/nowhere/x.npz")), _args(), VOCAB, dict(SPLIT))
    assert "split" in capsys.readouterr().out


def test_trained_checkpoint_records_its_split_rule(tmp_path):
    st = torch.load(_parent(tmp_path), weights_only=False)
    assert st["data_meta"]["split"] == TG.split_rule(SPLIT)
