#!/usr/bin/env bash
# One-time environment setup on a remote Linux GPU machine (over SSH).
#
#   cd Diffusion_project/ESPO-implementation
#   bash scripts/setup_remote.sh
#
# Overridable env vars:
#   PYTHON_VERSION   Python for the venv (default 3.12)
#   TORCH_INDEX_URL  PyTorch wheel index (default cu128; use .../cu121 or .../cu124 for older drivers)
#   HF_HOME          Hugging Face cache (default ~/.cache/huggingface; point it at a big disk)
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

echo "== GPU check"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
else
    echo "WARNING: nvidia-smi not found; training will fall back to CPU." >&2
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "== Installing uv (user-local)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "== Creating .venv (Python ${PYTHON_VERSION})"
uv venv --python "${PYTHON_VERSION}" .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "== Installing PyTorch from ${TORCH_INDEX_URL}"
uv pip install torch --index-url "${TORCH_INDEX_URL}"

echo "== Installing espo-implementation (+wandb)"
uv pip install -e ".[wandb]"

echo "== Sanity checks"
python - <<'PY'
import torch, transformers, peft
print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()} | transformers {transformers.__version__} | peft {peft.__version__}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU0: {p.name}, {p.total_memory / 2**30:.1f} GiB, sm_{p.major}{p.minor}")
PY
python -m pytest -q tests/test_espo.py

echo
echo "Done. Next steps:"
echo "  source .venv/bin/activate"
echo "  echo 'WANDB_API_KEY=...' > .env      # optional, read by --wandb"
echo "  tmux new -s espo                      # keeps the run alive if SSH drops"
echo "  bash scripts/train.sh configs/countdown_sdar.yaml   # edit the config first (wandb_project, steps, ...)"
