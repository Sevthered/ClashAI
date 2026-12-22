"""Every accepted Fireball: crop round its target at the decision and on the frame before impact (yellow ring = 2.5 tiles).
usage: fireball_sheet.py OUT_PREFIX RUN ...   Impact = first jump of near-white / yellow pixels in the ring, 1.2-3.8 s on."""
import glob, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import compare as c
RX, RY, W, H = 84, 68, 170, 150
out, cells = sys.argv[1], []
for run in sys.argv[2:]:
    F = sorted(glob.glob(str(c.LOGS.parent / "live_frames" / f"a{run[4:]}" / "*.jpg"))); ts = np.array([int(f[-16:-4]) / 1000 for f in F])
    for mi, m in enumerate([m for m in c.matches(run) if len(m) > 20], 1):
        for r in m:
            d = r["decision"]
            if not (d["play"] and r.get("accepted") and d.get("card") == "fireball"): continue
            t, (px, py) = r["t_host"], r["cell_px"]
            idx = [i for i in np.where((ts > t - .3) & (ts < t + 3.9))[0]]
            if len(idx) < 8: continue
            def hot(i):
                a = np.asarray(Image.open(F[i]).convert("RGB")).astype(int)[max(0, py - 60):py + 60, max(0, px - 70):px + 70]
                return ((a[..., 0] > 235) & (a[..., 1] > 170) & (a[..., 2] < 200)).mean()
            h = np.array([hot(i) for i in idx]); dt = ts[idx] - t; ok = np.where((dt > 1.2) & (h > h[dt < .3].mean() + .12))[0]
            k = ok[0] if len(ok) else None
            a = idx[int(np.argmin(abs(dt)))]; b = idx[(k - 1) if k is not None else int(np.argmin(abs(dt - 2.2)))]
            print(run, mi, "t", round(r["reads"]["t_sec"]), "target", round(d["x"] * 18, 1), round(d["y"] * 32, 1), "impact", None if k is None else round(float(dt[k]), 2))
            im = Image.new("RGB", (2 * W, H))
            for j, i in enumerate((a, b)):
                q = Image.open(F[i]).convert("RGB"); ImageDraw.Draw(q).ellipse((px - RX, py - RY, px + RX, py + RY), outline=(255, 255, 0), width=4)
                im.paste(q.crop((px - 170, py - 150, px + 170, py + 150)).resize((W, H)), (j * W, 0))
            ImageDraw.Draw(im).text((3, 3), f"{len(cells)}: {run[4:]} m{mi} t{r['reads']['t_sec']:.0f}", fill=(255, 255, 255)); cells.append(im)
n = 4
for p in range(0, len(cells), 24):
    s = Image.new("RGB", (n * (2 * W + 8), 6 * (H + 6)))
    for k, im in enumerate(cells[p:p + 24]): s.paste(im, ((k % n) * (2 * W + 8), (k // n) * (H + 6)))
    s.save(f"{out}{p // 24}.png")
