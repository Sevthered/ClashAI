"""Auto-label Goblin Barrels in flight, Barbarian Barrels rolling (and later Miner tunnels) on the agent's saved
frames (research/2026-12-21-barrel-miner/PLAN.md, S1).

A barrel flies from the enemy king tower in a straight line to where its goblins land. The decision log says where
and when the goblins were first read (``landings``); the frames saved before that (agent ``--save-frames``, file name
= host monotonic ms = the log's ``t_host``) hold the barrel somewhere on the king -> landing segment. Per frame the
moving object is what differs from the window's per-pixel median (the barrel passes each pixel only briefly), inside
a corridor around the segment; the largest such blob is the barrel. Boxes whose progress along the path does not
increase with time are dropped.

A Barbarian Barrel rolls straight down the board (towards me) from where it was cast and breaks into one Barbarian
where it stops, ~4.5 tiles on. The Barbarian is first read 1-2 s later, having walked on (a19-a23 and TV frames,
2026-12-21: the break shows 2-4 tiles above that read), so the searched path is (x, y - BB_PATH) -> the read.

    python -m pipeline.live.flight_label --log data/live_logs/auto18.jsonl --frames data/live_frames/a18 \\
        --out data/flight_labels/auto18.json --montage /tmp/m.jpg
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

ENEMY_KING_PX = (359.0, 234.0)       # mi9se_720x1280: board (9, 3) through the device warp (enemy king tower centre)
DEEP_Y = 17.0                         # tiles from the top: my half
BARREL_Y = 23.0                       # barrels are aimed at my princess towers (y ~25.5)
GROUP_R = 3.0
BB_MIN_Y = 14.0                       # a Barbarian Barrel's Barbarian first read at least this deep (river ~15-16)
BB_PATH = 8.0                         # tiles searched above the Barbarian's first read: roll (~4.5) + walk before read
WINDOW_S, AFTER_S = 3.2, 0.2
BB_WINDOW_S = 4.5                     # Barbarian Barrel: the break often shows 3+ s before the Barbarian's first read
CORRIDOR_PX, DIFF_T, MIN_AREA, END_SKIP = 70.0, 40, 350, 0.08


@dataclass
class Landing:
    kind: str                         # "barrel" | "miner" | "barb_barrel"
    t_host: float                     # host monotonic s of the read that first showed it
    t_sec: float
    x: float                          # tiles
    y: float


@dataclass
class FlightBox:
    frame: str
    kind: str
    t_rel: float                      # s before (-) the landing read
    box: tuple[int, int, int, int]    # x0, y0, x1, y1 in frame pixels
    progress: float                   # 0 at the king, 1 at the landing point
    area: int


def landings(rows: Sequence[dict]) -> list[Landing]:
    """Barrel: a plain goblin first read at y >= BARREL_Y (beside my princess towers, where barrels are aimed) with no
    goblin within GROUP_R tiles on the two reads before. Goblin Giant's spear goblins drop at the bridge (auto18) and
    a walking goblin is seen before it gets there, so neither counts. Miner: first Miner read in my half.
    Barbarian Barrel: a new Barbarian at y >= BB_MIN_Y that stays ALONE (no other Barbarian within GROUP_R on that
    read or the next; the Barbarians card drops five)."""
    out: list[Landing] = []
    hist: list = []                   # the last two reads' enemy units
    reads = [r for r in rows if "reads" in r]
    for i, r in enumerate(reads):
        en = [u for u in r["reads"]["units"] if u[1] == 1]
        nxt = [u for u in reads[i + 1]["reads"]["units"] if u[1] == 1] if i + 1 < len(reads) else []
        th, ts = float(r["t_host"]), float(r["reads"]["t_sec"])
        for u in en:
            seen = any(p[0] == u[0] and np.hypot(p[2] - u[2], p[3] - u[3]) < GROUP_R for h in hist for p in h)
            if seen:
                continue
            if u[0] == "miner" and u[3] >= DEEP_Y:
                out.append(Landing("miner", th, ts, float(u[2]), float(u[3])))
            elif u[0] == "goblin" and u[3] >= BARREL_Y:
                out.append(Landing("barrel", th, ts, float(u[2]), float(u[3])))
            elif u[0] == "barbarian" and u[3] >= BB_MIN_Y:
                near = lambda us: sum(p[0] == "barbarian" and np.hypot(p[2] - u[2], p[3] - u[3]) < GROUP_R
                                      for p in us)
                if near(en) <= 1 and near(nxt) <= 1:
                    out.append(Landing("barb_barrel", th, ts, float(u[2]), float(u[3])))
        hist = (hist + [en])[-2:]
    out.sort(key=lambda l: l.t_host)
    dedup: list[Landing] = []
    for l in out:                     # one landing per 4 s and kind (its goblins read over two reads)
        if not any(d.kind == l.kind and l.t_host - d.t_host < 4.0 for d in dedup):
            dedup.append(l)
    return dedup


def increasing_run(items: list, key, min_gain: float = 0.005) -> list:
    """Longest subsequence (in time order) whose ``key`` rises by at least ``min_gain`` each step: a moving object's
    progress. Replaces a greedy filter that one early outlier could hijack (review 2026-12-21)."""
    n = len(items)
    if n == 0:
        return []
    best, prev = [1] * n, [-1] * n
    for j in range(n):
        for i in range(j):
            if key(items[j]) - key(items[i]) >= min_gain and best[i] + 1 > best[j]:
                best[j], prev[j] = best[i] + 1, i
    j = max(range(n), key=lambda k: best[k])
    run = []
    while j >= 0:
        run.append(items[j]); j = prev[j]
    return run[::-1]


def king_px(warp, W: int = 720, H: int = 1280) -> tuple[float, float]:
    """The enemy King Tower's centre in frame px for this device (board (9, 3))."""
    if warp is None:
        return ENEMY_KING_PX
    fx, fy = warp.board_to_frame(0.5, 3.0 / 32.0)
    return fx * W, fy * H


def _seg_dist(px: np.ndarray, py: np.ndarray, a: tuple, b: tuple) -> tuple[np.ndarray, np.ndarray]:
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    L2 = dx * dx + dy * dy
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0.0, 1.0)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy)), t


def path_start(l: Landing, warp, W: int = 720, H: int = 1280) -> tuple[float, float]:
    """Frame px where landing ``l``'s object started: the enemy king tower for a Goblin Barrel (and Miner), the
    point BB_PATH tiles above the Barbarian's first read for a Barbarian Barrel."""
    if l.kind != "barb_barrel":
        return king_px(warp, W, H)
    fx, fy = warp.board_to_frame(l.x / 18.0, max(0.0, l.y - BB_PATH) / 32.0)
    return (fx * W, fy * H)


def label_landing(l: Landing, frames: Sequence[Path], warp, load) -> list[FlightBox]:
    """Boxes of the flying object on ``frames`` (all frame paths, sorted) before landing ``l``. ``warp``: board ->
    frame (``BoardWarp``); ``load(path) -> HxWx3 uint8``."""
    from scipy import ndimage
    t_ms = [int(f.stem.split("_")[-1]) for f in frames]
    end = l.t_host * 1000.0
    win = BB_WINDOW_S if l.kind == "barb_barrel" else WINDOW_S
    sel = [f for f, t in zip(frames, t_ms) if end - win * 1000 <= t <= end + AFTER_S * 1000]
    if len(sel) < 4:
        return []
    imgs = np.stack([load(f) for f in sel]).astype(np.int16)
    med = np.median(imgs, axis=0)
    fx, fy = warp.board_to_frame(l.x / 18.0, l.y / 32.0)
    H, W = imgs.shape[1:3]
    land = (fx * W, fy * H)
    yy, xx = np.mgrid[0:H, 0:W]
    dist, prog = _seg_dist(xx, yy, path_start(l, warp, W, H), land)
    corridor = (dist <= CORRIDOR_PX) & (prog > END_SKIP) & (prog < 1.0 - END_SKIP)
    out: list[FlightBox] = []
    for f, im in zip(sel, imgs):
        diff = np.abs(im - med).max(axis=2) > DIFF_T
        lab, n = ndimage.label(diff & corridor)
        if n == 0:
            continue
        areas = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        k = int(np.argmax(areas)) + 1
        if areas[k - 1] < MIN_AREA:
            continue
        ys, xs = np.nonzero(lab == k)
        t_rel = (int(f.stem.split("_")[-1]) - end) / 1000.0
        out.append(FlightBox(f.name, l.kind, round(t_rel, 3), (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                             round(float(prog[int(ys.mean()), int(xs.mean())]), 3), int(areas[k - 1])))
    # progress must rise in time: the longest such run (a blob jumping back is a unit, a still one is not flying)
    out.sort(key=lambda b: b.t_rel)
    return increasing_run(out, lambda b: b.progress)


# Detector-assisted labels (a20: frame differencing boxed banners, the Tesla range ring and stray movers on the
# yellow arena, and barrel_v2 trained on those learned nothing). A label is a detector peak >= DET_THR in a wider
# corridor (the barrel first rises ABOVE the king on screen) whose progress along the path does not go back; its box is
# the frame-difference blob on that peak when the blob has a barrel's size, else a DET_BOX square.
DET_THR, DET_CORRIDOR_PX, DET_MIN_PROG, DET_BOX = 0.4, 110.0, -0.15, 56
BLOB_MIN, BLOB_MAX, BLOB_ON_PEAK_PX = 25, 100, 40


def label_landing_det(l: Landing, frames: Sequence[Path], warp, load, detect) -> list[FlightBox]:
    """As ``label_landing`` but from ``detect(img) -> [(x, y, score)]`` peaks (frame px), checked against the path."""
    from scipy import ndimage
    t_ms = [int(f.stem.split("_")[-1]) for f in frames]
    end = l.t_host * 1000.0
    sel = [f for f, t in zip(frames, t_ms) if end - WINDOW_S * 1000 <= t <= end + AFTER_S * 1000]
    if len(sel) < 4:
        return []
    imgs = np.stack([load(f) for f in sel]).astype(np.int16)
    med = np.median(imgs, axis=0)
    fx, fy = warp.board_to_frame(l.x / 18.0, l.y / 32.0)
    H, W = imgs.shape[1:3]
    land = (fx * W, fy * H)
    ax, ay = king_px(warp, W, H)
    dx, dy = land[0] - ax, land[1] - ay
    L2 = dx * dx + dy * dy
    out: list[FlightBox] = []
    for f, im in zip(sel, imgs):
        best = None
        for x, y, sc in detect(im.astype(np.uint8)):
            if sc < DET_THR:
                continue
            t = ((x - ax) * dx + (y - ay) * dy) / L2
            d = abs((x - ax) * dy - (y - ay) * dx) / np.sqrt(L2)
            if not DET_MIN_PROG <= t <= 1.0 - END_SKIP or d > DET_CORRIDOR_PX:
                continue
            if best is None or sc > best[2]:
                best = (x, y, sc, t)
        if best is None:
            continue
        x, y, sc, t = best
        box = (int(x - DET_BOX / 2), int(y - DET_BOX / 2), int(x + DET_BOX / 2), int(y + DET_BOX / 2))
        diff = np.abs(im - med).max(axis=2) > DIFF_T
        r = BLOB_ON_PEAK_PX + BLOB_MAX // 2
        y0, y1, x0, x1 = max(0, int(y - r)), min(H, int(y + r)), max(0, int(x - r)), min(W, int(x + r))
        lab, n = ndimage.label(diff[y0:y1, x0:x1])
        for k in range(1, n + 1):
            ys, xs = np.nonzero(lab == k)
            bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
            cx, cy = x0 + xs.mean(), y0 + ys.mean()
            if BLOB_MIN <= bw <= BLOB_MAX and BLOB_MIN <= bh <= BLOB_MAX and np.hypot(cx - x, cy - y) <= BLOB_ON_PEAK_PX:
                box = (int(x0 + xs.min()), int(y0 + ys.min()), int(x0 + xs.max()), int(y0 + ys.max()))
                break
        t_rel = (int(f.stem.split("_")[-1]) - end) / 1000.0
        out.append(FlightBox(f.name, l.kind, round(t_rel, 3), box, round(float(t), 3), int(sc * 1000)))
    out.sort(key=lambda b: b.t_rel)
    return increasing_run(out, lambda b: b.progress)


# Miner tunnel (owner's idea, 2026-12-21): the Miner always digs out of the enemy King Tower, leaving a dirt trail.
# Frame-differencing on the king -> landing corridor boxed troops more often than trail (box review: ~70% junk), so
# the trail is tracked instead: dirt = pixels changed against the pre-tunnel frames and low in saturation; the trail
# is the dirt connected to the king's footprint; its tip is the trail pixel farthest from the king. A box is the tip
# while it keeps moving away from the king (the Miner has not surfaced yet).
TRAIL_BASE_S = (4.5, 3.6)            # pre-tunnel frames: this many seconds before the Miner's first read
TRAIL_WINDOW_S = 3.4
TRAIL_DIFF, TRAIL_SAT = 40, 90       # max-channel change vs the base; HSV saturation (0-255) below this = dirt
TRAIL_SEED_R = 110.0                 # frame px around the enemy king: the trail must touch this
TRAIL_DILATE, TRAIL_MIN_PX, TRAIL_BOX = 6, 120, 60
TRAIL_MIN_STEP = 8.0                 # px the tip must gain on the previous box to count as still moving
TRAIL_BELOW_KING = 60.0              # the tip must be this far below the king's centre (landings are in my half; the
                                     # king's own HP bar / animation and the TV hand above it are not a trail)
TRAIL_MAX_SPEED = 1200.0             # px/s a tip may advance (a Miner digs ~10.8 tiles/s, Fandom 2026-12; ~550 px/s seen)


def label_landing_trail(l: Landing, frames: Sequence[Path], warp, load) -> list[FlightBox]:
    """Boxes on the tip of a Miner's dirt trail before landing ``l`` (see the comment above)."""
    from PIL import Image
    from scipy import ndimage
    t_ms = [int(f.stem.split("_")[-1]) for f in frames]
    end = l.t_host * 1000.0
    base_f = [f for f, t in zip(frames, t_ms) if end - TRAIL_BASE_S[0] * 1000 <= t <= end - TRAIL_BASE_S[1] * 1000]
    sel = [f for f, t in zip(frames, t_ms) if end - TRAIL_WINDOW_S * 1000 <= t <= end + AFTER_S * 1000]
    if not base_f or len(sel) < 3:
        return []
    base = np.median(np.stack([load(f) for f in base_f]).astype(np.int16), axis=0)
    H, W = base.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    kx, ky = king_px(warp, W, H)
    seed = np.hypot(xx - kx, yy - ky) <= TRAIL_SEED_R
    kdist = np.hypot(xx - kx, yy - ky)
    cands: list[tuple] = []
    for f in sel:
        img = load(f)
        sat = np.asarray(Image.fromarray(img).convert("HSV"))[..., 1]
        dirt = (np.abs(img.astype(np.int16) - base).max(axis=2) > TRAIL_DIFF) & (sat < TRAIL_SAT)
        lab, n = ndimage.label(ndimage.binary_dilation(dirt, iterations=TRAIL_DILATE))
        if n == 0:
            continue
        touch = np.unique(lab[seed & (lab > 0)])
        trail = np.isin(lab, touch[touch > 0]) & dirt
        if trail.sum() < TRAIL_MIN_PX:
            continue
        d = np.where(trail & (yy >= ky + TRAIL_BELOW_KING), kdist, -1.0)
        iy, ix = np.unravel_index(int(np.argmax(d)), d.shape)
        reach = float(d[iy, ix])
        if reach <= TRAIL_SEED_R:
            continue
        t_rel = (int(f.stem.split("_")[-1]) - end) / 1000.0
        cands.append((t_rel, reach, ix, iy, f.name, int(trail.sum())))
    # the tip advances: longest run gaining >= TRAIL_MIN_STEP px per box and no faster than TRAIL_MAX_SPEED
    n = len(cands)
    best, prev = [1] * n, [-1] * n
    for j in range(n):
        for i in range(j):
            dt = cands[j][0] - cands[i][0]
            gain = cands[j][1] - cands[i][1]
            if dt > 0 and TRAIL_MIN_STEP <= gain <= TRAIL_MAX_SPEED * dt and best[i] + 1 > best[j]:
                best[j], prev[j] = best[i] + 1, i
    run = []
    if n:
        j = max(range(n), key=lambda k: best[k])
        while j >= 0:
            run.append(cands[j]); j = prev[j]
    run = run[::-1]
    full = max(1.0, float(np.hypot(*(np.array(_land_px(l, warp, W, H)) - [kx, ky]))))
    h = TRAIL_BOX // 2
    return [FlightBox(name, l.kind, round(t_rel, 3), (int(ix - h), int(iy - h), int(ix + h), int(iy + h)),
                      round(reach / full, 3), area) for t_rel, reach, ix, iy, name, area in run]


def _land_px(l: Landing, warp, W: int = 720, H: int = 1280) -> tuple[float, float]:
    fx, fy = warp.board_to_frame(l.x / 18.0, l.y / 32.0)
    return fx * W, fy * H


BB_CUT_PAD = (15, 40)                # px around a box (x, y below) where a read Barbarian ends the barrel phase


def cut_at_barbarian(boxes: list[FlightBox], frames_dir: Path, read_units, warp, W: int = 720, H: int = 1280) -> list:
    """Barbarian Barrel boxes up to the barrel's break: the first box (in time) whose area holds a Barbarian read by
    the unit detector ends the run (box review 2026-12-21: about half the boxes sat on the walking Barbarian, which
    the unit detector already sees). ``read_units(img) -> [Detection]``."""
    out = []
    for b in sorted(boxes, key=lambda b: b.t_rel):
        from PIL import Image
        img = np.asarray(Image.open(Path(frames_dir) / b.frame).convert("RGB"))
        x0, y0, x1, y1 = b.box
        hit = False
        for d in read_units(img):
            if d.bab not in ("barbarian", "elite_barbarian"):
                continue
            fx, fy = warp.board_to_frame(d.x, d.y)
            px, py = fx * W, fy * H
            if x0 - BB_CUT_PAD[0] <= px <= x1 + BB_CUT_PAD[0] and y0 - BB_CUT_PAD[0] <= py <= y1 + BB_CUT_PAD[1]:
                hit = True
                break
        if hit:
            break
        out.append(b)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--montage", type=Path, default=None)
    ap.add_argument("--device", default="mi9se_720x1280")
    ap.add_argument("--detector", type=Path, default=None,
                    help="flight_det model.pt: label from its peaks on the path (detector-assisted) instead of differencing")
    ap.add_argument("--kinds", nargs="+", default=["barrel", "miner", "barb_barrel"])
    a = ap.parse_args(argv)
    from PIL import Image, ImageDraw
    from pipeline import obs_contract as OC
    from .control import device_warp, load_device
    warp = device_warp(load_device(a.device), OC.load_deck("xbow30"))
    rows = [json.loads(x) for x in a.log.read_text(encoding="utf-8").splitlines() if x.strip()]
    frames = sorted(a.frames.glob("f_*.jpg"))
    load = lambda p: np.asarray(Image.open(p).convert("RGB"))
    detect = None
    if a.detector is not None:
        import torch
        from pipeline.flight_det import make_model, peaks, to_input
        net = make_model()
        net.load_state_dict(torch.load(a.detector, map_location="cpu"))
        net.eval()

        def detect(img):
            with torch.no_grad():
                hm = torch.sigmoid(net(torch.from_numpy(to_input(img)[None])))[0, 0].numpy()
            return peaks(hm, DET_THR)
    perc = None
    if "barb_barrel" in a.kinds:
        from .agent import XBOW30_BAB
        from .perception import Perception, to_ref
        perc = Perception(XBOW30_BAB)
        read_units = lambda img: perc.read_units(to_ref(img))
    result = []
    tiles = []
    for l in landings(rows):
        if l.kind not in a.kinds:
            continue
        if l.kind == "miner":
            boxes = label_landing_trail(l, frames, warp, load)
        elif l.kind == "barrel" and a.detector is not None:
            boxes = label_landing_det(l, frames, warp, load, detect)
        else:
            boxes = label_landing(l, frames, warp, load)
            if l.kind == "barb_barrel" and perc is not None:
                boxes = cut_at_barbarian(boxes, a.frames, read_units, warp)
        result.append({"landing": asdict(l), "boxes": [asdict(b) for b in boxes]})
        print(f"{l.kind} t={l.t_sec:.1f} at ({l.x:.1f},{l.y:.1f}): {len(boxes)} boxes "
              f"{[b.t_rel for b in boxes]}")
        for b in boxes:
            im = Image.open(a.frames / b.frame).convert("RGB")
            ImageDraw.Draw(im).rectangle(b.box, outline=(255, 0, 0), width=3)
            tiles.append(im.crop((0, 120, 720, 960)).resize((180, 210)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    if a.montage and tiles:
        cols = 10
        M = Image.new("RGB", (180 * cols, 210 * (-(-len(tiles) // cols))))
        for i, t in enumerate(tiles):
            M.paste(t, (180 * (i % cols), 210 * (i // cols)))
        M.save(a.montage, quality=85)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
