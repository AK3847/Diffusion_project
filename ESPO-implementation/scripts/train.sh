#!/usr/bin/env bash
# Launch ESPO training from a YAML config. Extra arguments override the config.
#
#   bash scripts/train.sh configs/countdown_sdar.yaml
#   bash scripts/train.sh configs/countdown_sdar.yaml --steps 10 --eval-every 0 --no-wandb
#   GPU=1 bash scripts/train.sh configs/countdown_sdar.yaml
#
# Run inside tmux so it survives SSH disconnects. Output: runs/<run_name>/ (train.log,
# metrics.jsonl, eval_history.jsonl, resolved_args.yaml, step_N/ adapters).
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f .venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

CONFIG="${1:-configs/countdown_sdar.yaml}"
[[ $# -gt 0 ]] && shift
if [[ ! -f "${CONFIG}" ]]; then
    echo "Config not found: ${CONFIG}" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv 2>/dev/null || true
exec python -u train.py --config "${CONFIG}" "$@"
