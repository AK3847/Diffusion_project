#!/usr/bin/env bash
# ESPO on Countdown with JetLM/SDAR-1.7B-Chat, for a single remote GPU.
#
# Run inside tmux (or with nohup) so it survives SSH disconnects:
#   tmux new -s espo
#   bash scripts/run_countdown_sdar.sh
#   # detach: Ctrl-b d   | reattach: tmux attach -t espo
# or:
#   nohup bash scripts/run_countdown_sdar.sh > countdown.out 2>&1 &
#
# Every setting below can be overridden from the shell, e.g.
#   GPU=1 STEPS=500 MU=4 bash scripts/run_countdown_sdar.sh
#
# Data (same as the ESPO paper):
#   train: Jiayi-Pan/Countdown-Tasks-3to4 (train split, 3-number problems)
#   test : data/countdown_cd3_test.jsonl (256 problems, copied from ESPO/dataset/)
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f .venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODEL="${MODEL:-JetLM/SDAR-1.7B-Chat}"

# Paper values (ESPO/recipes/run_countdown_llada.sh + train.yaml) unless noted.
GEN_LENGTH="${GEN_LENGTH:-256}"            # paper: max_completion_length 256
BLOCK_LENGTH="${BLOCK_LENGTH:-4}"          # SDAR's training block size (paper/LLaDA used 32)
DIFFUSION_STEPS="${DIFFUSION_STEPS:-256}"  # only used if CONF_THRESHOLD<=0 (then 1 token/step)
CONF_THRESHOLD="${CONF_THRESHOLD:-0.9}"    # SDAR's recommended dynamic threshold
TRAIN_TEMP="${TRAIN_TEMP:-1.0}"            # paper: generation_temperature 1.0
GROUP_SIZE="${GROUP_SIZE:-6}"              # paper: num_generations 6
PROMPTS_PER_STEP="${PROMPTS_PER_STEP:-16}" # paper: 16 prompts x 6 = 96 completions / step
MU="${MU:-8}"                              # paper: num_iterations 8
NUM_MC="${NUM_MC:-1}"                      # paper: 2. M=1 ~ no loss on Countdown (paper Fig. 4), half the ELBO cost
BETA="${BETA:-3e-3}"                       # paper: 3e-3 for Countdown
KL="${KL:-k2}"
CLIP_EPS="${CLIP_EPS:-0.2}"                # paper script passes --epsilon 0 for Countdown; 0.2 is ESPO's default
LR="${LR:-3e-6}"                           # paper: 3e-6 (8B, LoRA r128/a64); raise if reward stays flat
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-0.2}"
LORA_R="${LORA_R:-64}"
LORA_ALPHA="${LORA_ALPHA:-64}"

# Compute / memory knobs (lower these on a <40 GB GPU).
GEN_BATCH_SIZE="${GEN_BATCH_SIZE:-24}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-6}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"

STEPS="${STEPS:-1000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
SAVE_EVERY="${SAVE_EVERY:-100}"
SEED="${SEED:-42}"

RUN_NAME="${RUN_NAME:-countdown_sdar1.7b_mu${MU}_mc${NUM_MC}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-runs/${RUN_NAME}}"
mkdir -p "${OUTPUT_DIR}"

WANDB_FLAG=()
if [[ "${WANDB:-0}" == "1" ]]; then
    WANDB_FLAG=(--wandb --wandb-project "${WANDB_PROJECT:-espo}" --wandb-run-name "${RUN_NAME}")
fi

echo "Run: ${RUN_NAME} | GPU ${CUDA_VISIBLE_DEVICES} | output: ${OUTPUT_DIR}"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv 2>/dev/null || true

python -u train.py \
    --task countdown \
    --model "${MODEL}" \
    --gen-length "${GEN_LENGTH}" \
    --block-length "${BLOCK_LENGTH}" \
    --diffusion-steps "${DIFFUSION_STEPS}" \
    --confidence-threshold "${CONF_THRESHOLD}" \
    --train-temperature "${TRAIN_TEMP}" \
    --group-size "${GROUP_SIZE}" \
    --prompts-per-step "${PROMPTS_PER_STEP}" \
    --num-iterations "${MU}" \
    --num-mc "${NUM_MC}" \
    --kl-estimator "${KL}" \
    --beta "${BETA}" \
    --clip-eps "${CLIP_EPS}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --max-grad-norm "${MAX_GRAD_NORM}" \
    --lora-r "${LORA_R}" \
    --lora-alpha "${LORA_ALPHA}" \
    --gen-batch-size "${GEN_BATCH_SIZE}" \
    --micro-batch-size "${MICRO_BATCH_SIZE}" \
    --eval-batch-size "${EVAL_BATCH_SIZE}" \
    --steps "${STEPS}" \
    --eval-every "${EVAL_EVERY}" \
    --save-every "${SAVE_EVERY}" \
    --seed "${SEED}" \
    --output-dir "${OUTPUT_DIR}" \
    ${WANDB_FLAG[@]+"${WANDB_FLAG[@]}"} \
    2>&1 | tee -a "${OUTPUT_DIR}/train.log"
