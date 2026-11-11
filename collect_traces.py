"""Router training traces from calibration examples"""
import argparse
import json
import os
from pathlib import Path

import torch

from kvc.hub import DEFAULT_MODEL
from kvc.longbench import MAXGEN, build_input_ids, load_task
from kvc.model import KVModel
from kvc.policies.full import FullCache
from run_eval import load_model, stop_token_ids


class TracePolicy(FullCache):
    needs_scores = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--layers", default="8,16")
    ap.add_argument("--tokens_per_example", type=int, default=1024)
    ap.add_argument("--max_new", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=7500)
    ap.add_argument("--out_dir", default="traces")
    a = ap.parse_args()

    layers = [int(x) for x in a.layers.split(",")]
    subset = json.loads(Path("data/subset.json").read_text())["calib"]
    todo = []
    for task, ids in subset.items():
        by_id = {o["_id"]: o for o in load_task("data/data", task)}
        todo += [(task, by_id[i]) for i in ids]
    todo = [x for j, x in enumerate(todo) if j % a.num_shards == a.shard]
    out = Path(a.out_dir) / f"traces_shard{a.shard}of{a.num_shards}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)

    tok, hf = load_model(os.environ.get("KV_MODEL", DEFAULT_MODEL))
    km = KVModel(hf)
    stops = stop_token_ids(tok, hf)
    gen = torch.Generator().manual_seed(a.shard)
    records = []
    for j, (task, obj) in enumerate(todo):
        ids = build_input_ids(tok, task, obj, a.max_len)
        n = len(ids)
        res = km.generate(torch.tensor([ids], device=km.device), TracePolicy(),
                          max_new_tokens=min(a.max_new, MAXGEN[task]), stop_ids=stops,
                          capture_layers=layers)
        steps = max(1, len(res["tokens"]) - 1)
        cache = res["cache"]
        future = torch.stack([lc.future[:, :n].sum(0) for lc in cache.layers]) / steps
        h2o = torch.stack([(lc.score[:, :n] - lc.future[:, :n]).sum(0) for lc in cache.layers])
        k = min(a.tokens_per_example, n)
        idx = torch.randperm(n, generator=gen)[:k].sort().values
        records.append({
            "task": task, "_id": obj["_id"], "n": n, "idx": idx, "steps": steps,
            "future": future[:, idx].half().cpu(), "h2o": h2o[:, idx].half().cpu(),
            "hidden": {l: res["captured"][l][idx].half().cpu() for l in layers},
        })
        del res, cache
        print(f"{j + 1}/{len(todo)} {task} n={n} steps={steps}", flush=True)
        if (j + 1) % 20 == 0 or j + 1 == len(todo):
            torch.save(records, out)
    print("saved", out)


if __name__ == "__main__":
    main()
