#!/bin/bash
# train and evaluate router
#SBATCH -J kv-router
#SBATCH -p ice-gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH -C "H200|H100|A100-80GB|A100-40GB|L40S|A40"
#SBATCH -t 01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export PYTHONUNBUFFERED=1
.venv/bin/python train_router.py "$@"
