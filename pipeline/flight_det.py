"""Goblin Barrel in-flight detector: a tiny CenterNet-style heatmap CNN (our own code; no third-party detector)
(research/2026-12-21-barrel-miner/PLAN.md, S2).

Input: the arena crop ``CROP`` of a 720x1280 phone frame, downscaled by ``SCALE`` (720x900 -> 180x225), RGB in
[0, 1]. Runs in torch on CPU in the agent (12.5 ms a frame with preprocessing, 2 threads; no ONNX: the exporter needs
onnxscript, which the venv does not have). Output: one heatmap at stride ``STRIDE`` of the input (32 frame px per cell); a peak above the threshold is a
barrel centre (sub-cell offset ignored: +-16 px is ~0.4 tile).

Data (``build``): positives = ``flight_label`` boxes (progress <= ``MAX_PROGRESS``: the last stretch overlaps the
goblins on my tower); negatives = frames of the same matches more than ``NEG_GAP_S`` from any landing window, and
whole matches with no landing; frames inside a landing window but unlabelled are left out (the barrel may be there).
Synthetic positives paste barrel cut-outs from TRAINING positives onto negatives along random enemy-king -> target
paths (our own frames only; never APK assets, D8 §4). One positive Sample per frame carries every labelled centre in
it, so a second barrel / Miner in the same frame is never trained as background.

Report: per threshold, frame and event recall on the held-out positives (an event is found when any of its frames has
a peak within ``HIT_PX`` of its centre; held-out events whose labels have no usable box count as misses and are listed
in ``holdout_events_without_boxes``) and false-alarm frames on the validation negatives. For barrels also
``holdout_event_recall_live_rule``: the live confirmation rule (``pipeline.live.barrel.BarrelWatch.update_dets`` at
its ``THR``) replayed on each held-out event's frames from ``WIN_BEFORE_S`` before the landing read up to it, at 2 Hz
(every 2nd 4 fps frame; the ``_odd_frames`` key is the other phase), counting only a first answer at the right tower.
``--steps 0`` (with ``--load``) evaluates only: no model.pt, the report goes to report_eval.json, and ``--out`` may not
be the loaded model's own folder.

    python -m pipeline.flight_det train --labels data/flight_labels/auto18.json --frames data/live_frames/a18 \\
        --neg-frames data/live_frames/a17 --holdout-after 190 --out models/flight/barrel_v1
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

CROP = (0, 100, 720, 1000)            # x0, y0, x1, y1 in frame px: the arena (no HUD, no hand)
SCALE = 4
STRIDE = 8                            # heatmap cell = STRIDE input px = STRIDE * SCALE frame px
IN_W, IN_H = (CROP[2] - CROP[0]) // SCALE, (CROP[3] - CROP[1]) // SCALE          # 180 x 225
HM_W, HM_H = -(-IN_W // STRIDE), -(-IN_H // STRIDE)                                # 23 x 29
MAX_PROGRESS, NEG_GAP_S, WIN_BEFORE_S, WIN_AFTER_S = 0.9, 1.0, 5.0, 1.0   # 5 s: a Barbarian Barrel shows ~4 s early
KING_PX = (359.0, 234.0)
HIT_PX = 48.0                         # a peak this close to a labelled centre finds it
THRS = (0.3, 0.4, 0.5, 0.6)
TARGETS_PX = [(179, 825), (538, 825), (359, 917), (179, 700), (538, 700), (359, 760)]   # my towers and my half


def frame_ms(p: Path) -> int:
    return int(p.stem.split("_")[-1])


def to_input(img: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 720x1280 frame -> 3 x IN_H x IN_W float32."""
    x0, y0, x1, y1 = CROP
    c = img[y0:y1, x0:x1].astype(np.float32) / 255.0
    c = c.reshape(IN_H, SCALE, IN_W, SCALE, 3).mean(axis=(1, 3))
    return np.ascontiguousarray(c.transpose(2, 0, 1))


def frame_to_cell(x: float, y: float) -> tuple[float, float]:
    return (x - CROP[0]) / SCALE / STRIDE, (y - CROP[1]) / SCALE / STRIDE


def cell_to_frame(cx: float, cy: float) -> tuple[float, float]:
    return (cx + 0.5) * STRIDE * SCALE + CROP[0], (cy + 0.5) * STRIDE * SCALE + CROP[1]


def heatmap(centres: Sequence[tuple[float, float]], sigma: float = 0.8) -> np.ndarray:
    hm = np.zeros((HM_H, HM_W), np.float32)
    yy, xx = np.mgrid[0:HM_H, 0:HM_W]
    for x, y in centres:
        cx, cy = frame_to_cell(x, y)
        cx, cy = cx - 0.5, cy - 0.5
        hm = np.maximum(hm, np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)))
        ix, iy = int(np.clip(round(cx), 0, HM_W - 1)), int(np.clip(round(cy), 0, HM_H - 1))
        hm[iy, ix] = 1.0
    return hm


@dataclass
class Sample:
    path: Path
    centres: list = field(default_factory=list)       # frame px
    boxes: list = field(default_factory=list)
    event: Optional[int] = None                       # landing index of the FIRST box: decides the frame's split
    t_sec: Optional[float] = None                     # that landing's match time
    events: list = field(default_factory=list)        # landing index of each centre (event recall)


def _rp(p) -> Path:
    """Paths compared as resolved paths: an absolute and a relative spelling of one folder are the same folder."""
    return Path(p).resolve()


def log_for(frames_dir: Path) -> Optional[Path]:
    """The decision log beside a frame folder: live ``data/live_frames/aNN`` -> ``data/live_logs/autoNN.jsonl``; TV
    ``.../<id>/frames`` -> ``.../<id>/log.jsonl``."""
    import re
    d = Path(frames_dir)
    if d.name == "frames":
        return d.parent / "log.jsonl"
    m = re.fullmatch(r"a(\d+)", d.name)
    if m:
        return d.parent.parent / "live_logs" / f"auto{m.group(1)}.jsonl"
    return None


def landing_windows(frames_dir: Path) -> list[tuple[float, float]]:
    """(start, end) ms around EVERY landing (any kind) the folder's own log shows: frames there are never negatives,
    even when a label file is stale or missing (review 2026-12-21: 13 a23 flights were negatives)."""
    from pipeline.live.flight_label import landings
    lp = log_for(frames_dir)
    if lp is None or not lp.exists():
        return []
    rows = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [(l.t_host * 1000 - WIN_BEFORE_S * 1000, l.t_host * 1000 + WIN_AFTER_S * 1000) for l in landings(rows)]


def label_events(label_files: Sequence[Path], frame_dirs: Sequence[Path], kind: str = "barrel") -> list[dict]:
    """Every landing of ``kind`` in the label files that is not ``review: reject``, numbered as ``build`` numbers
    ``Sample.event``: {event, dir, t_host, t_sec, x, n_boxes, boxes}; ``boxes`` are the usable ones (progress <=
    MAX_PROGRESS). An event with none gives no Sample, so the report counts it, when held out, as a miss."""
    out: list[dict] = []
    for lf, fd in zip(label_files, frame_dirs):
        for item in json.loads(Path(lf).read_text(encoding="utf-8")):
            l = item["landing"]
            if l.get("kind") != kind or item.get("review") == "reject":
                continue
            boxes = [b for b in item["boxes"] if b["progress"] <= MAX_PROGRESS]
            out.append({"event": len(out), "dir": Path(fd), "t_host": l["t_host"], "t_sec": l.get("t_sec"),
                        "x": l.get("x"), "n_boxes": len(boxes), "boxes": boxes})
    return out


def build(label_files: Sequence[Path], frame_dirs: Sequence[Path], neg_dirs: Sequence[Path], kind: str = "barrel",
          pos_only: Sequence[Path] = ()):
    """-> (positives, negatives) Samples of landings of ``kind`` (one model per kind). One positive per frame with
    all its centres; its ``event`` / ``t_sec`` are its first box's (so a frame shared by two landings goes to the
    split of the first). Frame dirs in ``pos_only`` give positives only (TV replays: the bottom player's own barrels
    fly there unlabelled)."""
    pos_only = {_rp(d) for d in pos_only}
    by_frame: dict = {}
    for e in label_events(label_files, frame_dirs, kind):
        for b in e["boxes"]:
            p = e["dir"] / b["frame"]
            s = by_frame.get(_rp(p))
            if s is None:
                s = by_frame[_rp(p)] = Sample(p, event=e["event"], t_sec=e["t_sec"])
            x0, y0, x1, y1 = b["box"]
            s.centres.append(((x0 + x1) / 2, (y0 + y1) / 2))
            s.boxes.append(b["box"])
            s.events.append(e["event"])
    pos = list(by_frame.values())
    neg: list[Sample] = []
    gap = NEG_GAP_S * 1000
    for lf, fd in zip(label_files, frame_dirs):
        if _rp(fd) in pos_only:
            continue
        windows = []                                  # rejected landings too: neither positive nor negative
        for item in json.loads(Path(lf).read_text(encoding="utf-8")):
            l = item["landing"]
            if l.get("kind") == kind:
                end = l["t_host"] * 1000
                windows.append((end - WIN_BEFORE_S * 1000, end + WIN_AFTER_S * 1000))
        windows += landing_windows(Path(fd))
        for f in sorted(Path(fd).glob("f_*.jpg")):
            t = frame_ms(f)
            if not any(a - gap <= t <= b + gap for a, b in windows):
                neg.append(Sample(f))
    for nd in neg_dirs:
        win = landing_windows(Path(nd))
        neg += [Sample(f) for f in sorted(Path(nd).glob("f_*.jpg"))
                if not any(a - gap <= frame_ms(f) <= b + gap for a, b in win)]
    return pos, neg


def _held(t_sec, d, holdout_after: float, hold_dirs: set) -> bool:
    return (t_sec is not None and t_sec >= holdout_after) or _rp(d) in hold_dirs


def split_pos(pos: Sequence[Sample], holdout_after: float, holdout_dirs: Sequence[Path]):
    """-> (train, holdout) positives: landings at t_sec >= ``holdout_after`` and frames of ``holdout_dirs``."""
    hd = {_rp(d) for d in holdout_dirs}
    tr, hold = [], []
    for s in pos:
        (hold if _held(s.t_sec, s.path.parent, holdout_after, hd) else tr).append(s)
    return tr, hold


def held_events(events: Sequence[dict], holdout_after: float, holdout_dirs: Sequence[Path]) -> list[dict]:
    hd = {_rp(d) for d in holdout_dirs}
    return [e for e in events if _held(e["t_sec"], e["dir"], holdout_after, hd)]


def split_neg(neg: Sequence[Sample], share: float, whole_val_dirs: Sequence[Path]):
    """-> (train, val) negatives. Validation gets the LAST ``share`` (by time) of each folder -- the same matches the
    model trains on, only later in them (a random split would leak neighbouring frames of one moment) -- and every
    frame of ``whole_val_dirs`` (``--holdout-frames``, ``--neg-holdout-dirs``: matches the model never sees)."""
    whole = {_rp(d) for d in whole_val_dirs}
    by_dir: dict = {}
    for s in neg:
        by_dir.setdefault(_rp(s.path.parent), []).append(s)
    tr, val = [], []
    for d, ss in by_dir.items():
        ss = sorted(ss, key=lambda x: frame_ms(x.path))
        if d in whole:
            val += ss
            continue
        k = int(len(ss) * (1 - share))
        tr += ss[:k]
        val += ss[k:]
    return tr, val


def make_model():
    import torch.nn as nn

    def cbr(i, o, s=1, d=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, padding=d, dilation=d, bias=False), nn.BatchNorm2d(o),
                             nn.ReLU(inplace=True))
    return nn.Sequential(cbr(3, 16, 2), cbr(16, 16), cbr(16, 32, 2), cbr(32, 32), cbr(32, 64, 2), cbr(64, 64),
                         cbr(64, 64, d=2), nn.Conv2d(64, 1, 1))


def focal_loss(logits, target, alpha: float = 2.0, beta: float = 4.0):
    import torch
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = 1 - pos
    pl = -((1 - p) ** alpha) * torch.log(p) * pos
    nl = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p) * neg
    n = pos.sum().clamp(min=1.0)
    return (pl.sum() + nl.sum()) / n


def _in_px(x: float, y: float) -> tuple[float, float]:
    return (x - CROP[0]) / SCALE, (y - CROP[1]) / SCALE


class Paster:
    """Barrel cut-outs from training positives, pasted on negatives along random king -> target paths. Works on
    model inputs (3 x IN_H x IN_W), so nothing full-size is kept in memory."""

    def __init__(self, pos: Sequence[Sample], inp):
        self.cuts = []
        for s in pos:
            for x0, y0, x1, y1 in s.boxes:
                (a0, b0), (a1, b1) = _in_px(x0 - 2, y0 - 2), _in_px(x1 + 3, y1 + 3)
                a0, b0, a1, b1 = max(0, int(a0)), max(0, int(b0)), int(np.ceil(a1)), int(np.ceil(b1))
                if a1 - a0 >= 3 and b1 - b0 >= 3:
                    self.cuts.append(inp(s.path)[:, b0:b1, a0:a1].copy())

    def paste(self, x: np.ndarray, rng: random.Random) -> tuple[np.ndarray, list]:
        cut = self.cuts[rng.randrange(len(self.cuts))]
        if rng.random() < 0.5:
            cut = cut[:, :, ::-1]
        tx, ty = TARGETS_PX[rng.randrange(len(TARGETS_PX))]
        tx, ty = tx + rng.uniform(-60, 60), ty + rng.uniform(-40, 40)
        t = rng.uniform(0.1, MAX_PROGRESS)
        cx = KING_PX[0] + t * (tx - KING_PX[0]) + rng.uniform(-15, 15)
        cy = KING_PX[1] + t * (ty - KING_PX[1]) - rng.uniform(0, 40) * np.sin(np.pi * t)   # the arc rises
        h, w = cut.shape[1:]
        ix, iy = _in_px(cx, cy)
        x0, y0 = int(round(ix - w / 2)), int(round(iy - h / 2))
        if x0 < 0 or y0 < 0 or x0 + w > IN_W or y0 + h > IN_H:
            return x, []
        out = x.copy()
        out[:, y0:y0 + h, x0:x0 + w] = cut
        return out, [((x0 + w / 2) * SCALE + CROP[0], (y0 + h / 2) * SCALE + CROP[1])]


def peaks(hm: np.ndarray, thr: float) -> list[tuple[float, float, float]]:
    """(frame x, frame y, score) of local maxima above ``thr`` of a sigmoid heatmap."""
    out = []
    H, W = hm.shape
    for y in range(H):
        for x in range(W):
            v = hm[y, x]
            if v < thr:
                continue
            if v >= hm[max(0, y - 1):y + 2, max(0, x - 1):x + 2].max():
                fx, fy = cell_to_frame(x, y)
                out.append((fx, fy, float(v)))
    return out


def window_frames(ev: dict) -> list[Path]:
    """Frames of event ``ev``'s folder from WIN_BEFORE_S before its landing read up to that read."""
    end = ev["t_host"] * 1000
    return [f for f in sorted(Path(ev["dir"]).glob("f_*.jpg")) if end - WIN_BEFORE_S * 1000 <= frame_ms(f) <= end]


def live_rule_replay(seq: Sequence[tuple], t_end: float, phase: int = 0) -> Optional[tuple[float, str]]:
    """The live confirmation (``BarrelWatch.update_dets`` on ``peaks`` at barrel.THR) over ``seq`` = [(t s, sigmoid
    heatmap)] at 2 Hz (every 2nd frame from ``phase``), reads at t <= ``t_end`` -> (t, tower) of the first answer."""
    from pipeline.live.barrel import THR, BarrelWatch
    w = BarrelWatch()
    for t, hm in sorted(seq, key=lambda x: x[0])[phase::2]:
        if t > t_end:
            break
        th = w.update_dets(t, [(np.array([x, y]), sc) for x, y, sc in peaks(hm, THR)])
        if th is not None:
            return t, th.tower
    return None


def live_rule_hit(ev: dict, seq: Sequence[tuple], phase: int = 0) -> bool:
    """Event ``ev`` answered in time at the tower on its landing's side (board x < 9 tiles: left)."""
    r = live_rule_replay(seq, ev["t_host"], phase)
    if r is None:
        return False
    return ev.get("x") is None or r[1] == ("L" if ev["x"] < 9 else "R")


def holdout_report(hold: Sequence[Sample], hold_hms: Sequence[np.ndarray], val_hms: Sequence[np.ndarray],
                   hold_events: Sequence[dict], live: Optional[dict] = None) -> dict:
    """The report from sigmoid heatmaps of the held-out positives / validation negatives. Event recall is over
    ``hold_events`` (zero-box ones are misses); a frame counts as found only when every centre in it is. ``live``
    ({event: [(t s, heatmap)]}, barrels only) adds the live-rule recall."""
    ids = [e["event"] for e in hold_events]
    rep = {"n_holdout_pos": len(hold), "n_val_neg": len(val_hms), "n_holdout_events": len(ids),
           "holdout_events_without_boxes": [{k: (str(e[k]) if k == "dir" else e[k]) for k in
                                             ("event", "dir", "t_host", "t_sec") if k in e}
                                            for e in hold_events if e.get("n_boxes") == 0],
           "thr": {}}
    for thr in THRS:
        ev_hit = {i: False for i in ids}
        frame_hit = []
        for s, h in zip(hold, hold_hms):
            pk = peaks(h, thr)
            found = [any(np.hypot(px - x, py - y) <= HIT_PX for px, py, _ in pk) for x, y in s.centres]
            frame_hit.append(all(found))
            for e, f in zip(s.events or [s.event] * len(s.centres), found):
                if e in ev_hit:
                    ev_hit[e] = ev_hit[e] or f
        fp_frames = sum(bool(peaks(h, thr)) for h in val_hms)
        rep["thr"][str(thr)] = {"holdout_frame_recall": round(float(np.mean(frame_hit)), 3) if frame_hit else None,
                                "holdout_event_recall": f"{sum(ev_hit.values())}/{len(ev_hit)}",
                                "neg_frames_with_detection": f"{fp_frames}/{len(val_hms)}"}
    if live is not None:
        from pipeline.live.barrel import THR
        for phase, key in ((0, "holdout_event_recall_live_rule"), (1, "holdout_event_recall_live_rule_odd_frames")):
            hits = {e["event"]: live_rule_hit(e, live.get(e["event"], []), phase) for e in hold_events}
            rep[key] = f"{sum(hits.values())}/{len(hits)}"
            if phase == 0:
                rep["live_rule_missed_events"] = [i for i, h in hits.items() if not h]
        rep["live_rule_thr"] = THR
    return rep


def _outputs(a) -> tuple[Path, bool, str]:
    """-> (out dir, save model.pt?, report file name). ``--steps 0`` evaluates only: no model.pt, report_eval.json,
    and never into the loaded model's own folder (its report.json is that model's record)."""
    out = Path(a.out)
    if a.steps > 0:
        return out, True, "report.json"
    if a.load is not None and _rp(out) == _rp(a.load).parent:
        raise SystemExit(f"--steps 0 --out {out} is the folder of --load {a.load}: pick another --out")
    return out, False, "report_eval.json"


def train(a) -> int:
    import torch
    from PIL import Image
    out, save_model, report_name = _outputs(a)
    t0 = time.time()
    rng = random.Random(0)
    torch.manual_seed(0)
    cache: dict = {}

    def inp(p: Path) -> np.ndarray:
        """model input of frame ``p`` (float16 cache: ~240 KB a frame)"""
        if p not in cache:
            cache[p] = to_input(np.asarray(Image.open(p).convert("RGB"))).astype(np.float16)
        return cache[p].astype(np.float32)

    pos, neg = build(a.labels, a.frames, a.neg_frames, a.kind, a.pos_only)
    tr_pos, hold = split_pos(pos, a.holdout_after, a.holdout_frames)
    hold_ev = held_events(label_events(a.labels, a.frames, a.kind), a.holdout_after, a.holdout_frames)
    # validation negatives: the tail of each folder (same matches, later frames) + whole held-out folders
    tr_neg, val_neg = split_neg(neg, a.neg_holdout, list(a.holdout_frames) + list(a.neg_holdout_dirs))
    if a.max_neg and len(tr_neg) > a.max_neg:            # bound the input cache (~240 KB a frame)
        tr_neg = random.Random(1).sample(tr_neg, a.max_neg)
    if a.max_neg and len(val_neg) > a.max_neg // 2:
        val_neg = random.Random(2).sample(val_neg, a.max_neg // 2)
    print(f"positives train {len(tr_pos)} (events {sorted({s.event for s in tr_pos})}) holdout {len(hold)} "
          f"(events {[e['event'] for e in hold_ev]}); negatives train {len(tr_neg)} val {len(val_neg)}", flush=True)
    dev = a.device
    model = make_model().to(dev)
    if a.load:                                           # fine-tune from, or (--steps 0) evaluate, saved weights
        model.load_state_dict(torch.load(a.load, map_location=dev))
    if a.steps > 0:
        if not tr_pos or not tr_neg:
            raise SystemExit(f"nothing to train on: {len(tr_pos)} positives, {len(tr_neg)} negatives after the holdout")
        paster = Paster(tr_pos, inp)
        if a.kind == "barrel" and not paster.cuts:
            raise SystemExit("no barrel cut-outs big enough to paste")
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)

        def batch():
            xs, ys = [], []
            for _ in range(a.bs):
                r = rng.random()
                if r < 0.35:
                    s = tr_pos[rng.randrange(len(tr_pos))]
                    x, c = inp(s.path), s.centres
                elif r < 0.65 and a.kind == "barrel":   # synthetic paths are king -> target arcs: barrels only
                    x, c = paster.paste(inp(tr_neg[rng.randrange(len(tr_neg))].path), rng)
                else:
                    x, c = inp(tr_neg[rng.randrange(len(tr_neg))].path), []
                x = np.clip(x * rng.uniform(0.85, 1.15) + rng.uniform(-0.05, 0.05), 0, 1)
                xs.append(x.astype(np.float32))
                ys.append(heatmap(c))
            return (torch.from_numpy(np.stack(xs).astype(np.float32)).to(dev),
                    torch.from_numpy(np.stack(ys).astype(np.float32))[:, None].to(dev))

        model.train()
        for step in range(1, a.steps + 1):
            x, y = batch()
            loss = focal_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 100 == 0:
                print(json.dumps({"step": step, "loss": round(float(loss), 4), "s": round(time.time() - t0)}),
                      flush=True)
    model.eval()
    out.mkdir(parents=True, exist_ok=True)
    if save_model:
        torch.save(model.state_dict(), out / "model.pt")

    def predict(paths):
        res = []
        with torch.no_grad():
            for i in range(0, len(paths), 64):
                x = torch.from_numpy(np.stack([inp(p) for p in paths[i:i + 64]])).to(dev)
                res += list(torch.sigmoid(model(x))[:, 0].cpu().numpy())
        return res

    live = None
    if a.kind == "barrel":                                 # the live confirmation rule is the barrel's
        live = {}
        for e in hold_ev:
            fs = window_frames(e)
            live[e["event"]] = [(frame_ms(f) / 1000, h) for f, h in zip(fs, predict(fs))]
    report = {"n_train_pos": len(tr_pos),
              **holdout_report(hold, predict([s.path for s in hold]), predict([s.path for s in val_neg]), hold_ev,
                               live)}
    if a.load:
        report["load"] = str(a.load)
    report["steps"] = a.steps
    report["train_s"] = round(time.time() - t0)
    (out / report_name).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--labels", type=Path, nargs="+", required=True)
    t.add_argument("--frames", type=Path, nargs="+", required=True)
    t.add_argument("--neg-frames", type=Path, nargs="*", default=[])
    t.add_argument("--holdout-after", type=float, default=1e9, help="landings at t_sec >= this are held out")
    t.add_argument("--holdout-frames", type=Path, nargs="*", default=[], help="frame dirs held out whole (test)")
    t.add_argument("--neg-holdout", type=float, default=0.3, help="last share of each other dir's negatives -> val")
    t.add_argument("--neg-holdout-dirs", type=Path, nargs="*", default=[],
                   help="negative frame dirs held out whole for validation (matches the model never trains on)")
    t.add_argument("--pos-only", type=Path, nargs="*", default=[], help="frame dirs used for positives only")
    t.add_argument("--max-neg", type=int, default=0, help="subsample training negatives to this many (val: half)")
    t.add_argument("--kind", default="barrel", choices=["barrel", "barb_barrel", "miner"])
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--steps", type=int, default=1500)
    t.add_argument("--bs", type=int, default=32)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--device", default="mps")
    t.add_argument("--load", type=Path, default=None, help="start from these weights; with --steps 0, evaluate only "
                   "(report_eval.json, no model.pt; --out must not be this model's folder)")
    a = ap.parse_args(argv)
    return train(a)


if __name__ == "__main__":
    raise SystemExit(main())
