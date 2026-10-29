"""Pick fixed eval and calibration examples"""
import argparse
import json
import random
from pathlib import Path

EVAL_TASKS = ["qasper", "hotpotqa", "gov_report", "trec", "passage_retrieval_en", "lcc"]
CALIB_ONLY_TASKS = ["multifieldqa_en", "2wikimqa", "samsum", "triviaqa"]

ap = argparse.ArgumentParser()
ap.add_argument("--data_dir", default="data/data")
ap.add_argument("--n_eval", type=int, default=50)
ap.add_argument("--n_calib", type=int, default=30)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="data/subset.json")
a = ap.parse_args()

rng = random.Random(a.seed)
out = {"seed": a.seed, "eval": {}, "calib": {}}
for task in EVAL_TASKS + CALIB_ONLY_TASKS:
    ids = [json.loads(l)["_id"] for l in open(Path(a.data_dir) / f"{task}.jsonl")]
    rng.shuffle(ids)
    if task in EVAL_TASKS:
        out["eval"][task] = ids[: a.n_eval]
        out["calib"][task] = ids[a.n_eval: a.n_eval + a.n_calib]
    else:
        out["calib"][task] = ids[: a.n_calib]
Path(a.out).write_text(json.dumps(out, indent=1))
print({k: {t: len(v) for t, v in out[k].items()} for k in ("eval", "calib")})
