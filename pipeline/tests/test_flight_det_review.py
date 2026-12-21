"""flight_det review fixes (2026-12-21): eval-only runs never touch the loaded model's folder, holdout folders match
whatever way they are spelled, zero-box events are misses, one sample per frame with all its centres, the live
confirmation rule replayed on the holdout, and whole negative folders held out for validation."""
import json

import numpy as np
import pytest
from PIL import Image

from pipeline import flight_det as fd


def _frames(d, ms_list, size=(8, 8)):
    d.mkdir(parents=True, exist_ok=True)
    for ms in ms_list:
        Image.new("RGB", size).save(d / f"f_{ms:012d}.jpg")


def _item(t_host, t_sec, frames_boxes, x=14.5, kind="barrel"):
    return {"landing": {"kind": kind, "t_host": t_host, "t_sec": t_sec, "x": x, "y": 25.0},
            "boxes": [{"frame": f, "box": list(b), "progress": 0.5} for f, b in frames_boxes]}


# -- 1. --load with --steps 0 -------------------------------------------------------------------------------------

def _tiny_setup(tmp_path):
    torch = pytest.importorskip("torch")
    fr = tmp_path / "live_frames" / "a98"
    box = (520, 600, 560, 640)
    _frames(fr, [9000, 9500, 99000, 99500] + list(range(200000, 204000, 500)), size=(720, 1280))
    lab = tmp_path / "a98.json"
    lab.write_text(json.dumps([_item(10.0, 10.0, [("f_000000009000.jpg", box), ("f_000000009500.jpg", box)]),
                               _item(100.0, 100.0, [("f_000000099000.jpg", box), ("f_000000099500.jpg", box)]),
                               _item(150.0, 150.0, [])]))
    mdir = tmp_path / "models" / "barrel_vX"
    mdir.mkdir(parents=True)
    torch.save(fd.make_model().state_dict(), mdir / "model.pt")
    (mdir / "report.json").write_text("{\"original\": true}")
    args = ["train", "--labels", str(lab), "--frames", str(fr), "--holdout-after", "60", "--device", "cpu",
            "--load", str(mdir / "model.pt")]
    return mdir, args


def test_eval_only_writes_report_eval_and_no_model(tmp_path):
    mdir, args = _tiny_setup(tmp_path)
    out = tmp_path / "eval"
    assert fd.main(args + ["--steps", "0", "--out", str(out)]) == 0
    assert not (out / "model.pt").exists()
    assert not (out / "report.json").exists()
    rep = json.loads((out / "report_eval.json").read_text())
    assert rep["holdout_events_without_boxes"][0]["t_sec"] == 150.0
    assert rep["thr"]["0.5"]["holdout_event_recall"].endswith("/2")      # event 1 + the zero-box event 2
    assert "holdout_event_recall_live_rule" in rep


def test_eval_only_refuses_the_loaded_models_folder(tmp_path):
    mdir, args = _tiny_setup(tmp_path)
    before = (mdir / "model.pt").read_bytes()
    with pytest.raises(SystemExit):
        fd.main(args + ["--steps", "0", "--out", str(mdir / ".." / mdir.name)])
    assert (mdir / "model.pt").read_bytes() == before
    assert json.loads((mdir / "report.json").read_text()) == {"original": True}
    assert not (mdir / "report_eval.json").exists()


# -- 2. holdout folders by resolved path ---------------------------------------------------------------------------

def test_holdout_dirs_match_relative_and_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "live_frames" / "a98").mkdir(parents=True)
    rel = fd.Sample(fd.Path("live_frames/a98/f_000000001000.jpg"), [(1, 1)], event=0, t_sec=5.0)
    other = fd.Sample(fd.Path("live_frames/a97/f_000000001000.jpg"), [(1, 1)], event=1, t_sec=5.0)
    tr, hold = fd.split_pos([rel, other], 1e9, [tmp_path / "live_frames" / "a98"])
    assert hold == [rel] and tr == [other]
    tr, hold = fd.split_pos([rel, other], 1e9, [fd.Path("./live_frames/../live_frames/a98")])
    assert hold == [rel]


def test_pos_only_matches_resolved_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tv = tmp_path / "tv" / "frames"
    _frames(tv, [5000, 60000])
    lab = tmp_path / "tv.json"
    lab.write_text(json.dumps([_item(5.5, 50.0, [("f_000000005000.jpg", (0, 0, 4, 4))])]))
    pos, neg = fd.build([lab], [fd.Path("tv/frames")], [], "barrel", pos_only=[tv])
    assert len(pos) == 1 and neg == []


# -- 3. zero-box events are misses ----------------------------------------------------------------------------------

def test_zero_box_held_out_event_is_a_listed_miss(tmp_path):
    fr = tmp_path / "live_frames" / "a98"
    _frames(fr, [9000, 19000])
    lab = tmp_path / "a98.json"
    lab.write_text(json.dumps([_item(10.0, 100.0, [("f_000000009000.jpg", (520, 600, 560, 640))]),
                               _item(20.0, 110.0, []),
                               {"landing": {"kind": "barrel", "t_host": 30.0, "t_sec": 120.0}, "review": "reject",
                                "boxes": []}]))
    pos, _ = fd.build([lab], [fr], [], "barrel")
    events = fd.label_events([lab], [fr], "barrel")
    assert [e["event"] for e in events] == [0, 1]                         # rejected: no event at all
    assert [e["n_boxes"] for e in events] == [1, 0]
    tr, hold = fd.split_pos(pos, 60, [])
    hold_ev = fd.held_events(events, 60, [])
    perfect = [fd.heatmap(s.centres) for s in hold]
    rep = fd.holdout_report(hold, perfect, [], hold_ev)
    assert rep["thr"]["0.5"]["holdout_event_recall"] == "1/2"
    assert [e["event"] for e in rep["holdout_events_without_boxes"]] == [1]


# -- 4. one sample per frame -----------------------------------------------------------------------------------------

def test_one_sample_per_frame_with_all_centres(tmp_path):
    fr = tmp_path / "live_frames" / "a98"
    _frames(fr, [9000, 9500])
    lab = tmp_path / "a98.json"
    lab.write_text(json.dumps([
        _item(10.0, 10.0, [("f_000000009000.jpg", (100, 400, 120, 420)), ("f_000000009500.jpg", (100, 500, 120, 520))],
              kind="miner"),
        _item(10.2, 10.2, [("f_000000009500.jpg", (500, 500, 520, 520))], kind="miner")]))
    pos, _ = fd.build([lab], [fr], [], "miner")
    by = {s.path.name: s for s in pos}
    assert len(pos) == 2
    s = by["f_000000009500.jpg"]
    assert s.centres == [(110.0, 510.0), (510.0, 510.0)] and s.events == [0, 1] and s.event == 0
    assert len(s.boxes) == 2
    hm = fd.heatmap(s.centres)
    for x, y in s.centres:                                                 # neither box is trained as background
        cx, cy = fd.frame_to_cell(x, y)
        assert hm[int(round(cy - 0.5)), int(round(cx - 0.5))] == 1.0


def test_event_recall_counts_each_event_of_a_shared_frame(tmp_path):
    s = fd.Sample(fd.Path("a/f_000000009500.jpg"), [(110.0, 510.0), (510.0, 510.0)], events=[0, 1], event=0)
    only_first = fd.heatmap([(110.0, 510.0)])
    ev = [{"event": 0, "n_boxes": 1}, {"event": 1, "n_boxes": 1}]
    rep = fd.holdout_report([s], [only_first], [], ev)
    assert rep["thr"]["0.5"]["holdout_event_recall"] == "1/2"
    assert rep["thr"]["0.5"]["holdout_frame_recall"] == 0.0               # a frame counts only when all are found


# -- 5. the live confirmation rule -----------------------------------------------------------------------------------

def _seq(xs_ys, t0=10.0, dt=0.25):
    return [(t0 + i * dt, fd.heatmap([p]) if p else fd.heatmap([])) for i, p in enumerate(xs_ys)]


def test_live_rule_confirms_a_falling_barrel_on_its_side():
    seq = _seq([(538, 260 + 50 * i) for i in range(10)])
    hit = fd.live_rule_replay(seq, t_end=seq[-1][0] + 0.25)
    assert hit is not None and hit[1] == "R"
    ev = {"event": 0, "x": 14.5, "t_host": seq[-1][0] + 0.25}
    assert fd.live_rule_hit(ev, seq) is True
    assert fd.live_rule_hit(dict(ev, x=3.5), seq) is False               # first answer goes to the wrong tower


def test_live_rule_ignores_a_static_peak_and_reads_after_landing():
    static = _seq([(538, 600)] * 10)
    assert fd.live_rule_replay(static, t_end=20.0) is None
    seq = _seq([(538, 260 + 50 * i) for i in range(10)])
    assert fd.live_rule_replay(seq, t_end=seq[0][0] + 0.1) is None       # nothing confirmed by the landing read


def test_live_rule_runs_at_2hz():
    # detections only on odd 4 fps frames: the even-phase 2 Hz replay sees nothing, the odd one confirms
    seq = _seq([(538, 260 + 50 * i) if i % 2 else None for i in range(10)])
    assert fd.live_rule_replay(seq, t_end=20.0, phase=0) is None
    assert fd.live_rule_replay(seq, t_end=20.0, phase=1) is not None


def test_report_live_rule_only_for_barrel():
    seq = _seq([(538, 260 + 50 * i) for i in range(10)])
    ev = [{"event": 0, "x": 14.5, "t_host": 13.0, "n_boxes": 0}]
    rep = fd.holdout_report([], [], [], ev, live={0: seq})
    assert rep["holdout_event_recall_live_rule"] == "1/1"
    rep = fd.holdout_report([], [], [], ev, live=None)
    assert "holdout_event_recall_live_rule" not in rep


# -- 6. whole negative folders for validation -----------------------------------------------------------------------

def test_neg_holdout_dirs_go_whole_to_validation(tmp_path):
    a, b = tmp_path / "a17", tmp_path / "a19"
    na = [fd.Sample(a / f"f_{ms:012d}.jpg") for ms in range(0, 10000, 1000)]
    nb = [fd.Sample(b / f"f_{ms:012d}.jpg") for ms in range(0, 4000, 1000)]
    tr, val = fd.split_neg(na + nb, 0.3, [])
    assert sum(s.path.parent == b for s in tr) == 2 and len(val) == 3 + 2     # default: the tail of each folder
    assert {s.path.name for s in val if s.path.parent == a} == {f"f_{ms:012d}.jpg" for ms in (7000, 8000, 9000)}
    tr, val = fd.split_neg(na + nb, 0.3, [b])
    assert not any(s.path.parent == b for s in tr)
    assert sum(s.path.parent == b for s in val) == 4 and sum(s.path.parent == a for s in val) == 3


def test_cli_has_neg_holdout_dirs(tmp_path):
    mdir, args = _tiny_setup(tmp_path)
    negd = tmp_path / "live_frames" / "a97"
    _frames(negd, range(0, 3000, 500), size=(720, 1280))
    out = tmp_path / "eval"
    assert fd.main(args + ["--steps", "0", "--out", str(out), "--neg-frames", str(negd),
                           "--neg-holdout-dirs", str(negd)]) == 0
    rep = json.loads((out / "report_eval.json").read_text())
    assert rep["n_val_neg"] >= 6
