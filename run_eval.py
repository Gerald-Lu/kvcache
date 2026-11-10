"""Evaluate one config on the LongBench subset"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvc.hub import DEFAULT_MODEL, model_revision
from kvc.longbench import MAXGEN, build_input_ids, load_task, score_example
from kvc.model import KVModel
from kvc.policies import make_policy

TASKS = ["qasper", "hotpotqa", "gov_report", "trec", "passage_retrieval_en", "lcc"]


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg.setdefault("name", Path(path).stem)
    cfg.setdefault("policy_args", {})
    cfg.setdefault("tasks", TASKS)
    cfg.setdefault("n_per_task", 50)
    cfg.setdefault("max_len", 7500)
    return cfg


def stop_token_ids(tok, model):
    ids = set()
    for x in (tok.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(x, int):
            ids.add(x)
        elif isinstance(x, (list, tuple)):
            ids.update(x)
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot != tok.unk_token_id:
        ids.add(eot)
    return ids


def load_model(model_id, device="cuda"):
    rev = model_revision(model_id)
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
    hf = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, torch_dtype=torch.bfloat16,
                                              device_map=device, attn_implementation="sdpa")
    return tok, hf.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--out_root", default="results")
    ap.add_argument("--data_dir", default="data/data")
    ap.add_argument("--subset", default="data/subset.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model_id = os.environ.get("KV_MODEL") or cfg.get("model") or DEFAULT_MODEL
    out_dir = Path(args.out_root) / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(
        {**cfg, "model": model_id, "model_revision": model_revision(model_id)}))
    out_path = out_dir / f"preds_shard{args.shard}of{args.num_shards}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(l)["_id"] for l in out_path.read_text().splitlines() if l.strip()}

    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    subset = json.loads(Path(args.subset).read_text())["eval"]
    todo = []
    for task in cfg["tasks"]:
        by_id = {o["_id"]: o for o in load_task(args.data_dir, task)}
        todo += [(task, by_id[i]) for i in subset[task][:cfg["n_per_task"]]]
    todo = [x for j, x in enumerate(todo) if j % args.num_shards == args.shard]
    todo = [x for x in todo if x[1]["_id"] not in done]
    print(f"[{cfg['name']}] model={model_id} policy={cfg['policy']} {cfg['policy_args']} "
          f"| {len(todo)} examples to run, {len(done)} already done", flush=True)
    if not todo:
        return

    tok, hf = load_model(model_id)
    km = KVModel(hf)
    stops = stop_token_ids(tok, hf)
    t_start = time.time()
    with open(out_path, "a") as f:
        for j, (task, obj) in enumerate(todo):
            ids = build_input_ids(tok, task, obj, cfg["max_len"])
            policy = make_policy(cfg["policy"], **cfg["policy_args"])
            torch.cuda.reset_peak_memory_stats()
            res = km.generate(torch.tensor([ids], device=km.device), policy,
                              max_new_tokens=MAXGEN[task], stop_ids=stops)
            gen = [t for t in res["tokens"] if t not in stops]
            pred = tok.decode(gen, skip_special_tokens=True)
            score = score_example(task, pred, obj["answers"], obj.get("all_classes"))
            rec = {
                "task": task, "_id": obj["_id"], "score": score, "pred": pred,
                "answers": obj["answers"], "length": obj.get("length"),
                "prompt_tokens": len(ids), "gen_tokens": len(res["tokens"]),
                "kv_ratio_after_prefill": res["kv_ratio_after_prefill"],
                "kv_ratio_final": res["kv_ratio_final"],
                "kv_entries_final": res["kv_entries_final"],
                "prefill_s": res["prefill_s"], "compress_s": res["compress_s"],
                "decode_ms_per_tok": res["decode_ms_per_tok"],
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            del res
            el = time.time() - t_start
            print(f"{j + 1}/{len(todo)} {task} score={score:.3f} rho={rec['kv_ratio_final']:.3f} "
                  f"len={len(ids)} {el / (j + 1):.1f}s/ex", flush=True)


if __name__ == "__main__":
    main()
