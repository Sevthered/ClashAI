"""KataCR's hand-labelled arena frames (wty-yy/Clash-Royale-Detection-Dataset, MIT; images/part2: 568x896 arena
crops with Labelme JSON) -> frames on the mi9se 720x1280 layout plus flight_label-style label files, as extra
POSITIVES for flight_det (pass the frame folders as --pos-only: KataCR does not label every event in a frame).

Geometry (fitted 2026-12-21 on 6,966 frames, tower box centres): princess x 111.3 / 456.2 (11 tiles -> 31.35 px a
tile, board x0 = 1.7); the river centre (board row 16) at y 447.4; 25.0 px a tile down. Ours: tiles 32.56 x 26.23
px, board x0 65.5, river centre y 575.4. Checked with a grid overlay (towers, river and king within ~1 tile).

Classes kept (``bel`` 1 = the top player, the opponent on our screen):
  * ``goblin-barrel1``                         -> barrel (in flight, from the top King Tower)
  * ``barbarian-barrel1``, ``-barrel1_attack`` -> barb_barrel (rolling / breaking)
  * ``dirt0``                                  -> miner (the BOTTOM player's tunnel, so the frame is flipped
                                                  vertically to put it coming down from the top King Tower)
KataCR boxes the whole trail in segments (several ``dirt`` boxes), where our own labels box only the tip.

    python -m pipeline.live.katacr_frames --src data/ext/katacr/repo/images/part2 --out data/ext/katacr_conv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SRC_W, SRC_H = 568, 896
SX, SY = 32.56 / 31.35, 26.23 / 25.0
OX, OY = 65.5 - 1.7 * SX, 575.4 - 447.4 * SY
KINDS = {"goblin-barrel1": ("barrel", False), "barbarian-barrel1": ("barb_barrel", False),
         "barbarian-barrel1_attack": ("barb_barrel", False), "dirt0": ("miner", True)}


def to_ours(x: float, y: float) -> tuple[float, float]:
    return OX + x * SX, OY + y * SY


def convert(img: np.ndarray, flip: bool) -> np.ndarray:
    from PIL import Image
    im = Image.fromarray(img)
    if flip:
        im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    big = im.resize((round(SRC_W * SX), round(SRC_H * SY)), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (720, 1280))
    canvas.paste(big, (round(OX), round(OY)))
    return np.asarray(canvas)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from PIL import Image
    items: dict[str, list] = {k: [] for k, _ in set(KINDS.values())}
    n = 0
    for js in sorted(a.src.rglob("*.json")):
        d = json.loads(js.read_text(encoding="utf-8"))
        if (d.get("imageWidth"), d.get("imageHeight")) != (SRC_W, SRC_H):
            continue
        by_kind: dict[tuple, list] = {}
        for sh in d.get("shapes", []):
            if sh.get("label") in KINDS and len(sh.get("points", [])) >= 2:
                by_kind.setdefault(KINDS[sh["label"]], []).append(sh["points"])
        if not by_kind:
            continue
        src = np.asarray(Image.open(js.with_suffix(".jpg")).convert("RGB"))
        for (kind, flip), shapes in by_kind.items():
            n += 1
            name = f"f_{n:012d}.jpg"                     # sequential ids: these frames have no clock
            fd = a.out / kind / "frames"
            fd.mkdir(parents=True, exist_ok=True)
            Image.fromarray(convert(src, flip)).save(fd / name, quality=90)
            boxes = []
            for (x0, y0), (x1, y1) in (s[:2] for s in shapes):
                if flip:
                    y0, y1 = SRC_H - y0, SRC_H - y1
                (ax, ay), (bx, by) = to_ours(min(x0, x1), min(y0, y1)), to_ours(max(x0, x1), max(y0, y1))
                boxes.append({"frame": name, "kind": kind, "t_rel": 0.0, "box": [int(ax), int(ay), int(bx), int(by)],
                              "progress": 0.5, "area": int((bx - ax) * (by - ay))})
            items[kind].append({"landing": {"kind": kind, "t_host": n / 1000.0, "t_sec": None, "x": None, "y": None,
                                            "source": str(js)}, "boxes": boxes, "review": "katacr"})
    for kind, its in items.items():
        if its:
            (a.out / kind).mkdir(parents=True, exist_ok=True)
            (a.out / kind / "labels.json").write_text(json.dumps(its, indent=1), encoding="utf-8")
            print(f"{kind}: {len(its)} frames, {sum(len(i['boxes']) for i in its)} boxes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
