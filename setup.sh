#!/bin/bash
# Python env plus LongBench and model download
set -euo pipefail
cd "$(dirname "$0")"
REPO=$(pwd)
export HF_HOME=$REPO/.hf
MODEL=${KV_MODEL:-$(.venv/bin/python -c "from kvc.hub import DEFAULT_MODEL; print(DEFAULT_MODEL)" 2>/dev/null || echo NousResearch/Meta-Llama-3-8B-Instruct)}

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user -q uv
  export PATH=$HOME/.local/bin:$PATH
fi
[ -x .venv/bin/python ] || uv venv --python 3.11 .venv
VIRTUAL_ENV=$REPO/.venv uv pip install -q -r requirements.txt --index-strategy unsafe-best-match
.venv/bin/python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"

if [ ! -f data/data/qasper.jsonl ]; then
  mkdir -p data
  curl -L -o data/longbench_data.zip https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip
  (cd data && unzip -q -o longbench_data.zip && rm longbench_data.zip)
fi
echo "LongBench data: $(ls data/data | wc -l) files"

.venv/bin/python - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
from kvc.hub import model_revision
mid = sys.argv[1]
print(snapshot_download(mid, revision=model_revision(mid),
                        allow_patterns=["*.json", "*.safetensors", "tokenizer*"]))
PY
mkdir -p logs results
echo "Setup done. Run experiments with: bash slurm/submit.sh <group-or-config>"
