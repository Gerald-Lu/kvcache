"""Train and evaluate the router"""
import argparse
import glob
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from kvc.router import Router

ap = argparse.ArgumentParser()
ap.add_argument("--traces", default="traces")
ap.add_argument("--layer", type=int, default=8)
ap.add_argument("--hidden", type=int, default=512)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--rank_weight", type=float, default=1.0)
ap.add_argument("--val_frac", type=float, default=0.2)
ap.add_argument("--out", default="checkpoints/router_l{layer}.pt")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0), random.seed(0), np.random.seed(0)

recs = [r for f in sorted(glob.glob(f"{a.traces}/traces_shard*.pt")) for r in torch.load(f)]
assert recs, f"no traces in {a.traces}/"
random.shuffle(recs)
n_val = max(1, int(len(recs) * a.val_frac))
val, train = recs[:n_val], recs[n_val:]
print(f"{len(train)} train / {len(val)} val examples, layer {a.layer}")


def target(y):
    # log attention relative to example mean
    y = y.float()
    return torch.log(y / y.mean(-1, keepdim=True).clamp(min=1e-12) + 1e-4)


def features(r):
    h = r["hidden"][a.layer].float()
    rel = (r["idx"].float() / r["n"])[:, None]
    return torch.cat([h, rel], 1)


def rank_loss(pred, y, n_pairs=4096):
    i = torch.randint(0, y.shape[0], (n_pairs,), device=y.device)
    j = torch.randint(0, y.shape[0], (n_pairs,), device=y.device)
    sign = torch.sign(y[i] - y[j])
    return F.softplus(-sign * (pred[i] - pred[j])).mean()


def recall_at(score, true, frac=0.2):
    k = max(1, int(len(true) * frac))
    top_true = set(torch.topk(true, k).indices.tolist())
    top_pred = set(torch.topk(score, k).indices.tolist())
    return len(top_true & top_pred) / k


L = recs[0]["future"].shape[0]
d_in = recs[0]["hidden"][a.layer].shape[1] + 1
model = Router(d_in, a.hidden, L).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(train))
tr = [(features(r).to(dev), target(r["future"]).T.contiguous().to(dev)) for r in train]

for ep in range(a.epochs):
    model.train()
    random.shuffle(tr)
    tot = 0.0
    for x, y in tr:
        p = model(x)
        loss = F.smooth_l1_loss(p, y) + a.rank_weight * rank_loss(p, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        tot += loss.item()
    if ep % 5 == 0 or ep == a.epochs - 1:
        print(f"epoch {ep} loss {tot / len(tr):.4f}", flush=True)

model.eval()
res = {m: {"spearman": [], "recall@20": []} for m in ("router", "h2o", "h2o_norm", "recency", "random")}
with torch.no_grad():
    for r in val:
        true = r["future"].float().mean(0)
        pos = r["idx"].float()
        scorers = {
            "router": model(features(r).to(dev)).mean(1).cpu(),
            "h2o": r["h2o"].float().mean(0),
            "h2o_norm": r["h2o"].float().mean(0) / (r["n"] - pos),
            "recency": pos,
            "random": torch.rand(len(pos)),
        }
        for m, s in scorers.items():
            res[m]["spearman"].append(spearmanr(s.numpy(), true.numpy()).correlation)
            res[m]["recall@20"].append(recall_at(s, true))
summary = {m: {k: float(np.nanmean(v)) for k, v in d.items()} for m, d in res.items()}
print(f"\nheld-out ({len(val)} examples, layer-avg target)")
print(f"{'scorer':10s} {'spearman':>9s} {'recall@20%':>11s}")
for m, d in summary.items():
    print(f"{m:10s} {d['spearman']:9.3f} {d['recall@20']:11.3f}")
out = Path(a.out.format(layer=a.layer))
out.parent.mkdir(parents=True, exist_ok=True)
torch.save({"state_dict": model.state_dict(), "layer": a.layer, "hidden": a.hidden,
            "n_out": L, "d_in": d_in}, out)
Path(str(out).replace(".pt", "_eval.json")).write_text(json.dumps(summary, indent=1))
print("saved", out)
