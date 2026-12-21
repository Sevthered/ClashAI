"""flight_det.build: rejected items give nothing, positives-only folders give no negatives, and frames around ANY
landing in a folder's own log never become negatives (review 2026-12-21)."""
import json

from PIL import Image

from pipeline.flight_det import build


def _frames(d, ms_list):
    d.mkdir(parents=True)
    for ms in ms_list:
        Image.new("RGB", (8, 8)).save(d / f"f_{ms:012d}.jpg")


def _log(path, landing_t):
    rows = [{"t_host": landing_t - 1.0, "reads": {"t_sec": 9.0, "units": []}},
            {"t_host": landing_t, "reads": {"t_sec": 10.0, "units": [["goblin", 1, 3.5, 27.0, 0.6]]}}]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows))


def test_build_windows_rejects_and_pos_only(tmp_path):
    live = tmp_path / "live_frames" / "a98"
    _frames(live, [1000, 9000, 20000, 40000])
    _log(tmp_path / "live_logs" / "auto98.jsonl", 20.0)            # a barrel landing at 20 s the label file misses
    lab = tmp_path / "a98.json"
    lab.write_text(json.dumps([
        {"landing": {"kind": "barrel", "t_host": 9.5}, "review": "reject",
         "boxes": [{"frame": "f_000000009000.jpg", "box": [0, 0, 4, 4], "progress": 0.5}]}]))
    tv = tmp_path / "tv" / "frames"
    _frames(tv, [5000, 6000])
    tvlab = tmp_path / "tv" / "labels.json"
    tvlab.write_text(json.dumps([
        {"landing": {"kind": "barrel", "t_host": 6.5, "t_sec": 50.0},
         "boxes": [{"frame": "f_000000006000.jpg", "box": [0, 0, 4, 4], "progress": 0.4}]}]))
    neg = tmp_path / "live_frames" / "a99"
    _frames(neg, [1000, 30000, 31000])
    _log(tmp_path / "live_logs" / "auto99.jsonl", 31.0)            # a negative folder with a landing at 31 s
    pos, negs = build([lab, tvlab], [live, tv], [neg], "barrel", pos_only=[tv])
    names = {(s.path.parent.name, s.path.name) for s in negs}
    assert [s.path.name for s in pos] == ["f_000000006000.jpg"]     # TV positive only; the rejected one is gone
    assert ("a98", "f_000000009000.jpg") not in names                # rejected window: not a negative either
    assert ("a98", "f_000000020000.jpg") not in names                # log landing missing from the label file
    assert ("a98", "f_000000040000.jpg") in names and ("a98", "f_000000001000.jpg") in names
    assert not any(p == "frames" for p, _ in names)                  # positives-only folder
    assert ("a99", "f_000000031000.jpg") not in names and ("a99", "f_000000030000.jpg") not in names
    assert ("a99", "f_000000001000.jpg") in names
