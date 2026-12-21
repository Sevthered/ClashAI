"""TV Royale replay frames (HF ``chrisrca/clash-royale-tv-replays``: 540x960 PNG in ``frames.parquet``) -> frames and
a decision-style log in the live agent's format, so ``flight_label`` finds barrel / Miner / Barbarian Barrel events
on them unchanged.

Geometry (measured 2026-12-21 on arena_31/00817d9d frame 300, tower footprint centres): the TV board spans
x 56.7-485.0 and y 176.8-793.0 (tile 23.8 x 19.26 px); ours (mi9se_720x1280) spans x 65.5-651.6 and y 155.7-995.1.
Each TV frame is scaled by those ratios and pasted on a 720x1280 canvas so the board lands on ours. The TV
"Time left" box (443, 125)-(540, 178) is pasted on our timer box (600, 42)-(720, 115) so the timer reader works.
Hands, elixir and tower HP are not mapped (not needed for events).

Bottom player = "mine" (side 0), top player = enemy (side 1), as on our phone. Time: the timer gives whole
seconds; frames inside one timer second are spread evenly over it (the set drops duplicate frames, so frame ids
are not a clock). Units are logged at READ_HZ like the agent (2 reads/s); every frame is saved for labelling.

    python -m pipeline.live.tv_frames --parquet data/ext/tvreplays/arena_31/<id>/frames.parquet \\
        --out data/ext/tv_conv/<id>
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

TV_BOARD = (56.7, 176.8, 485.0, 793.0)        # x0, y0, x1, y1 (TV px)
OUR_BOARD = (65.5, 155.7, 651.6, 995.1)
TV_TIMER, OUR_TIMER = (443, 125, 540, 178), (600, 42, 720, 115)
READ_HZ = 2.0


def convert(tv: np.ndarray) -> np.ndarray:
    """540x960x3 TV frame -> 720x1280x3 frame with the board on our board's pixels."""
    from PIL import Image
    sx = (OUR_BOARD[2] - OUR_BOARD[0]) / (TV_BOARD[2] - TV_BOARD[0])
    sy = (OUR_BOARD[3] - OUR_BOARD[1]) / (TV_BOARD[3] - TV_BOARD[1])
    im = Image.fromarray(tv)
    big = im.resize((round(tv.shape[1] * sx), round(tv.shape[0] * sy)), Image.Resampling.BILINEAR)
    ox, oy = round(OUR_BOARD[0] - TV_BOARD[0] * sx), round(OUR_BOARD[1] - TV_BOARD[1] * sy)
    canvas = Image.new("RGB", (720, 1280))
    canvas.paste(big, (ox, oy))
    t = im.crop(TV_TIMER).resize((OUR_TIMER[2] - OUR_TIMER[0], OUR_TIMER[3] - OUR_TIMER[1]), Image.Resampling.BICUBIC)
    canvas.paste(t, OUR_TIMER[:2])
    return np.asarray(canvas)


def clock(t_secs: list) -> list:
    """Per-frame elapsed seconds from whole-second timer reads (None = no read): frames sharing a timer second are
    spread evenly across it; unread frames get None."""
    out: list = [None] * len(t_secs)
    i = 0
    while i < len(t_secs):
        if t_secs[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < len(t_secs) and t_secs[j + 1] in (None, t_secs[i]):
            j += 1
        run = [k for k in range(i, j + 1) if t_secs[k] is not None]
        for n, k in enumerate(run):
            out[k] = float(t_secs[i]) + n / len(run)
        i = j + 1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="dir: frames/ (f_<ms>.jpg) and log.jsonl")
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq
    from PIL import Image
    from .agent import XBOW30_BAB, _jsonable
    from .perception import Perception
    perc = Perception(XBOW30_BAB)
    tab = pq.read_table(a.parquet, columns=["frame_id", "image"])
    order = np.argsort(tab.column("frame_id").to_numpy())
    imgs = tab.column("image")
    fr_dir = a.out / "frames"
    fr_dir.mkdir(parents=True, exist_ok=True)
    reads = []
    for n, k in enumerate(order):
        tv = np.asarray(Image.open(io.BytesIO(imgs[int(k)].as_py()["bytes"])).convert("RGB"))
        img = convert(tv)
        reads.append(perc.read(img))
        Image.fromarray(img).save(fr_dir / f"tmp_{n:06d}.jpg", quality=90)
    t = clock([r.t_sec if r.in_battle else None for r in reads])
    last_read = -1e9
    n_rows = 0
    with (a.out / "log.jsonl").open("w", encoding="utf-8") as log:
        for n, (r, tk) in enumerate(zip(reads, t)):
            tmp = fr_dir / f"tmp_{n:06d}.jpg"
            if tk is None:
                tmp.unlink()
                continue
            name = f"f_{int(round(tk * 1000)):012d}.jpg"
            tmp.rename(fr_dir / name)
            if tk - last_read >= 1.0 / READ_HZ - 1e-6:
                last_read = tk
                rec = {"t_host": round(tk, 3), "frame": name, "reads": _jsonable(r)}
                rec["reads"]["t_sec"] = round(tk, 3)
                log.write(json.dumps(rec) + "\n")
                n_rows += 1
    print(f"{a.parquet.parent.name}: {len(reads)} frames, {sum(x is not None for x in t)} in battle, {n_rows} reads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
