#!/usr/bin/env bash
# Evaluate base SDAR-1.7B-Chat or an ESPO adapter on the ESPO Countdown test set (256 problems).
#
#   bash scripts/eval_countdown_sdar.sh                                   # base model
#   ADAPTER=runs/<run>/step_1000 bash scripts/eval_countdown_sdar.sh      # tuned
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f .venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export TOKENIZERS_PARALLELISM=false

MODEL="${MODEL:-JetLM/SDAR-1.7B-Chat}"
ADAPTER="${ADAPTER:-}"
GEN_LENGTHS="${GEN_LENGTHS:-128 256 512}"  # paper evaluates Countdown at 128/256/512
OUT="${OUT:-${ADAPTER:-runs/base_sdar1.7b}/eval_countdown.json}"

ADAPTER_FLAG=()
if [[ -n "${ADAPTER}" ]]; then
    ADAPTER_FLAG=(--adapter-path "${ADAPTER}")
fi

# shellcheck disable=SC2086
python -u evaluate.py \
    --task countdown \
    --model "${MODEL}" \
    ${ADAPTER_FLAG[@]+"${ADAPTER_FLAG[@]}"} \
    --gen-lengths ${GEN_LENGTHS} \
    --block-length "${BLOCK_LENGTH:-4}" \
    --steps-divisor 1 \
    --confidence-threshold "${CONF_THRESHOLD:-0.9}" \
    --batch-size "${BATCH_SIZE:-64}" \
    --output-file "${OUT}"
