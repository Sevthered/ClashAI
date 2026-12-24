"""train_gen --state-every: a run killed anywhere and started again ends exactly like one that was never killed (CPU)."""
from __future__ import annotations

import json
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from pipeline import train_gen as TG  # noqa: E402
from pipeline.tests.test_train_gen_selection import TINY, _write  # noqa: E402

ARGS = [*TINY, "--bs", "16", "--epochs", "3", "--lr", "0.01"]


class Killed(Exception):
    pass


def _run(data, out, *extra, kill_at=None):
    real, calls = TG.losses, {"n": 0}

    def losses(*a, **k):
        calls["n"] += 1
        if calls["n"] == kill_at:
            raise Killed
        return real(*a, **k)
    with mock.patch("torch.cuda.is_available", return_value=False), mock.patch.object(TG, "losses", losses):
        TG.main(["--data", str(data), "--out-dir", str(out), *ARGS, *extra])
    return calls["n"]


def _hist(out):
    drop = ("seconds", "train_seconds")
    return [{k: v for k, v in h.items() if k not in drop} for h in json.loads((out / "hist_gen_s0.json").read_text())["hist"]]


@pytest.mark.parametrize("live", [[], ["--live-inputs"]])
def test_killed_and_resumed_equals_uninterrupted(tmp_path, live):
    data = _write(tmp_path)
    n = _run(data, tmp_path / "a", *live)
    per_epoch = n // 3
    assert per_epoch >= 4
    for kill_at in (per_epoch + 4, 2 * per_epoch + 1):          # inside epoch 2 (off a state step); first step of epoch 3
        out = tmp_path / f"b{kill_at}"
        with pytest.raises(Killed):
            _run(data, out, "--state-every", "2", *live, kill_at=kill_at)
        done = _run(data, out, "--state-every", "2", *live)
        assert done < n - per_epoch + 1                          # it did not start over
        a, b = (torch.load(d / "gen_s0.pt", weights_only=False) for d in (tmp_path / "a", out))
        assert a["epoch"] == b["epoch"] and all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
        assert _hist(tmp_path / "a") == _hist(out)


def test_refuses_the_state_of_another_run(tmp_path):
    data = _write(tmp_path)
    with pytest.raises(Killed):
        _run(data, tmp_path / "o", "--state-every", "2", kill_at=4)
    with pytest.raises(ValueError, match="other arguments"):
        _run(data, tmp_path / "o", "--state-every", "2", "--no-mirror")


def test_batches_built_ahead_change_nothing(tmp_path):
    """--state-every aside, a run with the batch thread equals one that builds each batch when it is needed; errors come through and the thread ends."""
    import threading
    data = _write(tmp_path); _run(data, tmp_path / "a", "--live-inputs")
    with mock.patch.object(TG, "prefetch", lambda make, items, depth=3: (make(i) for i in items)):
        _run(data, tmp_path / "b", "--live-inputs")
    a, b = (torch.load(tmp_path / d / "gen_s0.pt", weights_only=False) for d in "ab")
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"]) and _hist(tmp_path / "a") == _hist(tmp_path / "b")
    n = threading.active_count(); assert list(TG.prefetch(lambda x: x * 2, range(50))) == [2 * x for x in range(50)]
    with pytest.raises(ZeroDivisionError): list(TG.prefetch(lambda x: 1 / x, [1, 0]))
    g = TG.prefetch(lambda x: x, range(10 ** 6)); next(g); g.close(); assert threading.active_count() == n


def test_trimmed_batches_give_the_same_losses_and_a_run_may_switch(tmp_path):
    import numpy as np
    from pipeline.eval_gen import GenRows, load_model
    from pipeline.dataset import load as load_ds
    data = _write(tmp_path); _run(data, tmp_path / "a"); cpu = torch.device("cpu"); m, _ = load_model(tmp_path / "a" / "gen_s0.pt", cpu); m.eval()
    arrs, _ = load_ds(data); rows = GenRows(arrs, np.where(arrs["split"] == 0)[0], cpu); b = rows.batch(np.where(arrs["split"] == 0)[0][:32]); t = TG.trim_units(b)
    most = int(b["mask"].sum(1).max()); assert most + TG.U_SPARE <= t["mask"].shape[1] < b["mask"].shape[1] and t["tok"].shape[1] == t["mask"].shape[1] and int(t["mask"].sum()) == int(b["mask"].sum())
    with torch.no_grad(): x, y = TG.losses(m, b, mirror=False, grid="lattice")[1], TG.losses(m, t, mirror=False, grid="lattice")[1]
    assert x.keys() == y.keys() and all(abs(x[k] - y[k]) < 1e-5 for k in x)
    with pytest.raises(Killed): _run(data, tmp_path / "s", "--state-every", "2", "--live-inputs", kill_at=7)          # started without, continued with it
    _run(data, tmp_path / "s", "--state-every", "2", "--live-inputs", "--trim-units"); assert len(_hist(tmp_path / "s")) == 3
