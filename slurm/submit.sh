#!/bin/bash
# submit configs as SLURM arrays
set -euo pipefail
cd "$(dirname "$0")/.."
TARGET=${1:?usage: bash slurm/submit.sh <group-or-config>}
NUM_SHARDS=${NUM_SHARDS:-2}
PARTS=${PARTITIONS:-ice-gpu,coc-gpu}
mkdir -p logs results
if [ -f "configs/groups/$TARGET.txt" ]; then
  mapfile -t NAMES < <(grep -v -E '^\s*(#|$)' "configs/groups/$TARGET.txt")
else
  NAMES=("$TARGET")
fi
for name in "${NAMES[@]}"; do
  cfg="configs/$name.yaml"
  [ -f "$cfg" ] || { echo "missing $cfg"; exit 1; }
  cmd=(sbatch --parsable -p "$PARTS" -J "kv-$name" --array=0-$((NUM_SHARDS - 1)) slurm/eval.sbatch "$cfg" "$NUM_SHARDS")
  if [ -n "${DRY_RUN:-}" ]; then
    echo "[dry run] ${cmd[*]}"
  else
    echo "submitted $name as job $("${cmd[@]}") ($NUM_SHARDS shards)"
  fi
done
