"""Contact sheet of every confirmation of any rule on auto24-27: frame at confirm and +1.0 / +2.0 s.
usage: sheet.py DETS.pkl gbno.pkl OUT.png"""
import glob, pickle, sys
import numpy as np
from PIL import Image, ImageDraw
import rules as R
D = pickle.load(open(sys.argv[1], "rb"))["dets"]; gb, no = pickle.load(open(sys.argv[2], "rb"))
names = list(R.RULES); cells = []
for tag, M in (("GB", gb), ("no", no)):
    for m in M:
        seq = [(r[0], r[1]) for r in m["rows"]]; t0 = seq[0][0]
        c = {n: R.run(f, seq, D, lambda i: "goblin_barrel" in m["rows"][i][2]) for n, f in R.RULES.items()}
        ev = []
        for t in sorted(sum((v for n, v in c.items() if tag == "GB" or n != "always 0.5"), [])):
            if not ev or t - ev[-1] > 3: ev.append(t)
        fr = sorted(glob.glob(str(R.ROOT / f"data/live_frames/a{m['run']}/f_*.jpg"))); ts = np.array([int(f[-16:-4]) / 1000 for f in fr])
        for t in ev:
            who = "".join("NL5S"[k] if any(abs(x - t) <= 3 for x in c[n]) else "-" for k, n in enumerate(names))
            im = Image.new("RGB", (3 * 118, 190))
            for j, dt in enumerate((0, 1, 2.2)):
                im.paste(Image.open(fr[int(np.argmin(abs(ts - t - dt)))]).convert("RGB").crop((40, 60, 690, 1010)).resize((117, 171)), (j * 118, 19))
            ImageDraw.Draw(im).text((2, 3), f"{len(cells)} {tag} a{m['run']} +{t - t0:.0f}s {who}", fill=(255, 255, 0)); cells.append(im)
            print(len(cells) - 1, tag, m["run"], round(t - t0), who, [(int(x), int(y), round(s, 2)) for tt, f in seq if t - 2.6 <= tt <= t for x, y, s in D[f]], m["deck"] if tag == "no" else "")
n = 5; W = Image.new("RGB", (n * 360, 195 * ((len(cells) + n - 1) // n)))
for k, im in enumerate(cells): W.paste(im, ((k % n) * 360, (k // n) * 195))
W.save(sys.argv[3])
