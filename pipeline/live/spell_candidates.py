"""Spell-label candidates from saved match frames: where to look, so a person labels moments, not whole matches.

    python -m pipeline.live.spell_candidates --frames DIR --log ranked8.jsonl --out DIR [--sheets]

Frames are ``agent.py --save-frames`` JPEGs (``f_<host monotonic ms>.jpg``, 4 fps) and the agent's decision log of the
same match (host time -> match time, my own plays). Per frame, on the board area shrunk to 8 px per tile:
  * change = per-pixel max |RGB difference| against the frame ``LAG_S`` earlier;
  * a candidate is a connected blob of strongly changed pixels (``DIFF`` on 0-255) covering at least ``MIN_TILES``
    tiles whose mean brightness rose by ``MIN_BRIGHT`` (explosions, Zap / Lightning flashes, Freeze, the Log's
    dust: spell effects brighten an area at once; walking troops change small areas);
  * dropped: blobs within ``OWN_S`` after and ``OWN_R`` tiles of one of MY plays (its placement ring, caption and,
    for my spells, the effect), and anything within ``BANNER_S`` of the timer banners (60 s left, x2 elixir, 30 s
    left, overtime), which flash across the river;
  * blobs on consecutive frames within ``MERGE_S`` and ``MERGE_R`` tiles are one candidate.
Output: ``candidates.json`` (match time, host ms, centre in tiles from the top-left, area, brightness) and, with
``--sheets``, one PNG per 4 candidates, each a strip of 3 frames (-0.5 s, peak, +0.5 s) with the blob boxed.
Labelling result format (written by hand): ``labels.json`` = {host_ms: "fireball" | "own" | "none" | ...}.
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path

import numpy as np

CROP = (40, 130, 680, 1030)              # board area in the 720x1280 frame (left, top, right, bottom), with margin
PX_PER_TILE = 8
# tuned on match 8 (2026-12-21): 22 candidates, and my own Fireball (with own-play removal off) shows as one 31-tile
# blob at the enemy tower, +84 brightness; 60 / 3 / 40 gave 44 candidates, mostly troop fights
LAG_S, DIFF, MIN_TILES, MIN_BRIGHT = 0.5, 100, 4.0, 60.0
OWN_S, OWN_R = 3.5, 6.0                  # 6 tiles: a building's range ring (Tesla ~5.5) and the placement overlay
OWN_SPELL_S = 5.5                        # my Fireball / Log effects arrive ~2 s after the tap (projectile flight)
OWN_SPELLS = frozenset({"fireball", "the_log"})
START_S = 4.0                            # the intro (VS screen fading into the arena) is not the match
BANNER_T, BANNER_S = (120.0, 150.0, 180.0, 240.0), 3.0
BANNER_ROWS = (11.0, 20.0)               # tiles from the top: the banners cross the river band only
MERGE_S, MERGE_R = 1.0, 3.0


def _load(path: Path) -> np.ndarray:
    from PIL import Image
    l, t, r, b = CROP
    w = int(round((r - l) / 32.56 * PX_PER_TILE))                      # tile = 32.56 x 26.23 px at 720x1280
    h = int(round((b - t) / 26.23 * PX_PER_TILE))
    return np.asarray(Image.open(path).convert("RGB").crop(CROP).resize((w, h), Image.Resampling.BOX), np.int16)


def _to_tiles(cx: float, cy: float, shape) -> tuple[float, float]:
    """Blob centre in the shrunk crop -> tiles from the board's top-left (devices/mi9se_720x1280 geometry)."""
    h, w = shape[:2]
    px = CROP[0] + cx / w * (CROP[2] - CROP[0])
    py = CROP[1] + cy / h * (CROP[3] - CROP[1])
    return (px - 65.5) / 32.56, (py - 155.7) / 26.23


def find(frames: Path, log: Path) -> list[dict]:
    from scipy import ndimage
    rows = [json.loads(l) for l in open(log, encoding="utf-8")]
    dec = [r for r in rows if "decision" in r]
    hs = [r["t_host"] for r in dec]
    tm = [r["reads"]["t_sec"] for r in dec]

    def match_t(h: float) -> float:
        i = min(max(bisect.bisect_left(hs, h), 0), len(hs) - 1)
        return tm[i] + (h - hs[i])

    own = [(r["reads"]["t_sec"], r["decision"]["x"] * 18, r["decision"]["y"] * 32,
            OWN_SPELL_S if r["decision"].get("card") in OWN_SPELLS else OWN_S) for r in dec
           if r["decision"]["play"] and r.get("accepted", True)]
    files = sorted(frames.glob("f_*.jpg"), key=lambda f: int(f.stem.split("_")[1]))
    # the last decision's read is still the battle; the crown / result animation that follows is not
    files = [f for f in files if hs and hs[0] - 1 <= int(f.stem.split("_")[1]) / 1000 <= hs[-1] - 3.0]
    times = [int(f.stem.split("_")[1]) / 1000 for f in files]
    cache: dict[int, np.ndarray] = {}

    def img(i: int) -> np.ndarray:
        if i not in cache:
            cache[i] = _load(files[i])
            for k in [k for k in cache if k < i - 8]:
                del cache[k]
        return cache[i]

    raw = []
    for i in range(len(files)):
        j = bisect.bisect_left(times, times[i] - LAG_S)
        if j >= i:
            continue
        a, b = img(j), img(i)
        diff = np.abs(b - a).max(-1)
        lab, n = ndimage.label(diff > DIFF)
        if not n:
            continue
        sizes = ndimage.sum(np.ones_like(diff), lab, range(1, n + 1))
        for k in np.nonzero(sizes >= MIN_TILES * PX_PER_TILE ** 2)[0]:
            m = lab == k + 1
            bright = float(b[m].mean() - a[m].mean())
            if bright < MIN_BRIGHT:
                continue
            ys, xs = np.nonzero(m)
            tx, ty = _to_tiles(xs.mean(), ys.mean(), diff.shape)
            t = match_t(times[i])
            if t < START_S:
                continue
            if any(0 <= t - ot <= ow and np.hypot(tx - ox, ty - oy) <= OWN_R for ot, ox, oy, ow in own):
                continue
            if BANNER_ROWS[0] <= ty <= BANNER_ROWS[1] and any(abs(t - bt) <= BANNER_S for bt in BANNER_T):
                continue
            raw.append({"t": round(t, 2), "host_ms": int(times[i] * 1000), "x": round(tx, 2), "y": round(ty, 2),
                        "tiles": round(float(sizes[k]) / PX_PER_TILE ** 2, 2), "bright": round(bright, 1),
                        "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], "shape": list(diff.shape)})
    out: list[dict] = []
    for c in sorted(raw, key=lambda c: c["t"]):
        prev = next((o for o in reversed(out) if c["t"] - o["t_last"] <= MERGE_S
                     and np.hypot(c["x"] - o["x"], c["y"] - o["y"]) <= MERGE_R), None)
        if prev is None:
            out.append({**c, "t_last": c["t"], "frames": 1})
        else:
            prev["t_last"], prev["frames"] = c["t"], prev["frames"] + 1
            if c["tiles"] > prev["tiles"]:
                prev.update({k: c[k] for k in ("host_ms", "x", "y", "tiles", "bright", "box")})
    return out


def sheets(frames: Path, cands: list[dict], out: Path) -> None:
    from PIL import Image, ImageDraw
    files = sorted(frames.glob("f_*.jpg"), key=lambda f: int(f.stem.split("_")[1]))
    ms = [int(f.stem.split("_")[1]) for f in files]
    W, H = 240, 300
    for s in range(0, len(cands), 4):
        sheet = Image.new("RGB", (3 * W, 4 * H), "black")
        d = ImageDraw.Draw(sheet)
        for r, c in enumerate(cands[s:s + 4]):
            for j, dt in enumerate((-500, 0, 500)):
                k = bisect.bisect_left(ms, c["host_ms"] + dt)
                k = min(max(k, 0), len(files) - 1)
                im = Image.open(files[k]).convert("RGB").crop(CROP).resize((W, H))
                sheet.paste(im, (j * W, r * H))
                if dt == 0:
                    h, w = c["shape"]
                    x0, y0, x1, y1 = c["box"]
                    d.rectangle([j * W + x0 * W / w, r * H + y0 * H / h, j * W + x1 * W / w, r * H + y1 * H / h],
                                outline=(255, 0, 255), width=2)
            d.text((4, r * H + 2), f"#{s + r} t={c['t']:.1f} host={c['host_ms']}", fill=(255, 255, 0))
        sheet.save(out / f"cands_{s // 4:02d}.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sheets", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    cands = find(a.frames, a.log)
    (a.out / "candidates.json").write_text(json.dumps(cands, indent=1), encoding="utf-8")
    if a.sheets:
        sheets(a.frames, cands, a.out)
    print(f"{len(cands)} candidates -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
