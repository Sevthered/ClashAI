"""Peak raw goblin probability (either side channel) within 3 tiles of my answered princess tower, mask off.
Real barrels = events whose opponent deck had shown a Goblin Barrel; +1.5..+2.7 s = goblins standing at the tower
(checked by eye on a contact sheet). Control = the same tower at +5.5..+6.5 s, goblins gone. usage: raw_probs.py mask_ab.json"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.live.agent import XBOW30_BAB
from pipeline.live.perception import COLS, ROWS, UNIT_VIEW_BOX, Perception, crop, to_ref
P = Perception(XBOW30_BAB, threads=1)
g = P.units.index("goblin")
res = {"goblins": [], "control": []}
for r in json.load(open(sys.argv[1])):
    if "goblin_barrel" not in r["deck"]:
        continue
    tx, ty = (3.5 if r["tower"] == "L" else 14.5), 25.5
    for f in r["frames"]:
        k = "goblins" if 1.5 <= f["dt"] <= 2.7 else "control" if f["dt"] >= 5.5 else None
        if k is None:
            continue
        ref = to_ref(np.asarray(Image.open(ROOT / f"data/live_frames/a{r['run']}/{f['f']}").convert("RGB")))
        pr = P.units_m.run(None, {P.units_m.get_inputs()[0].name: np.ascontiguousarray(crop(ref, UNIT_VIEW_BOX)[None])})[0][0]
        sub = pr.shape[1] // ROWS
        yy, xx = np.indices(pr.shape[1:]); near = np.hypot((xx + .5) / sub - tx, (yy + .5) / sub - ty) <= 3
        res[k].append((float(pr[2 * g + 1][near].max()), float(pr[2 * g][near].max()), float(pr[1::2][:, near].max())))
for k, v in res.items():
    v = np.array(v)
    print(k, "frames", len(v), "| enemy-goblin peak p50 %.2f p75 %.2f" % tuple(np.percentile(v[:, 0], [50, 75])),
          "| share >=0.4: %.2f  >=0.2: %.2f  >=0.1: %.2f" % tuple((v[:, 0] >= t).mean() for t in (.4, .2, .1)),
          "| as MINE >=0.4: %.2f" % (v[:, 1] >= .4).mean(), "| any enemy unit >=0.4: %.2f" % (v[:, 2] >= .4).mean())
