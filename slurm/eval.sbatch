#!/bin/bash
# evaluate one config shard
#SBATCH -J kv-eval
#SBATCH -p ice-gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB|A100-40GB|L40S|A40"
#SBATCH -t 00:25:00
#SBATCH -o logs/%x_%A_%a.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
CONFIG=${1:?usage: sbatch slurm/eval.sbatch configs/<name>.yaml [num_shards]}
NUM_SHARDS=${2:-1}
SHARD=${SLURM_ARRAY_TASK_ID:-0}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HOME=$PWD/.hf
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) config=$CONFIG shard=$SHARD/$NUM_SHARDS model=${KV_MODEL:-default}"
.venv/bin/python run_eval.py --config "$CONFIG" --shard "$SHARD" --num_shards "$NUM_SHARDS"
