"""One-off (2026-12-24): the first d256x6 run had no --state-every and died in epoch 3. Build a state file from its epoch-2
checkpoint so the run continues there. Weights, history and learning-rate position are the real ones; AdamW's moments start
empty and the shuffling stream is new, so it is not bit-equal to an uninterrupted run."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from pipeline.model_gen import GenModel

out, tag, per_epoch = Path("logs/gen2"), "d256x6_s0", 11612            # steps per epoch: train.log
target = out / f"state_gen_{tag}.pt"
if target.exists():
    sys.exit(f"{target} exists: nothing to salvage")
st = torch.load(out / f"gen_{tag}.pt", map_location="cpu", weights_only=False)
hist = json.loads((out / f"hist_gen_{tag}.json").read_text())["hist"]
a, done = st["args"], len(hist)
assert st["epoch"] == done == 2, (st["epoch"], done)                   # the saved weights are the last epoch's
model = GenModel(d=a["d"], layers=a["layers"], d_c=a["d_c"], n_cards=len(st["card_vocab"]), feature_version=a["feature_version"])
model.load_state_dict(st["model"])
opt = torch.optim.AdamW(model.parameters(), lr=a["lr"], weight_decay=0.01)
steps = a["epochs"] * per_epoch
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a["lr"], total_steps=steps, pct_start=0.05)
for _ in range(done * per_epoch):
    opt.step(); sched.step()
rng = np.random.default_rng(1000 + a["seed"])
gen = torch.Generator(device="cuda"); gen.manual_seed(1000 + a["seed"])
torch.manual_seed(1000 + a["seed"])
torch.save({"args": {k: v for k, v in a.items() if k != "state_every"}, "steps": steps, "epoch": done, "nb": 0,
            "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
            "perm_state": rng.bit_generator.state, "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(), "live_gen": gen.get_state(), "tot": 0.0, "parts_acc": {}, "hist": hist,
            "best": max(h["select_score"] for h in hist), "stale": 0, "seconds": hist[-1]["seconds"]}, target)
print(f"wrote {target}: continue at epoch {done + 1}, lr {sched.get_last_lr()[0]:.2e}")
