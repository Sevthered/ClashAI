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
