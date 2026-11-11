#!/bin/bash
# collect router traces per shard
#SBATCH -J kv-traces
#SBATCH -p ice-gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB|A100-40GB|L40S|A40"
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%A_%a.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
NUM_SHARDS=${1:-1}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HOME=$PWD/.hf
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
.venv/bin/python collect_traces.py --shard "${SLURM_ARRAY_TASK_ID:-0}" --num_shards "$NUM_SHARDS"
