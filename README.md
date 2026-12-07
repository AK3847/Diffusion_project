# Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective

> **Course:** Diffusion Models for Generative AI — CS7.510 (M26)
> **Team:** *We got Latent!* — Abdul Kadir Nalawala & Mohd. Zeeshan
> **Reference Paper:** Ou et al. (2025), [*Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective*](https://arxiv.org/abs/2512.03759) (`arXiv:2512.03759`)

## Overview

Autoregressive RL algorithms such as GRPO rely on token-level causal likelihoods $\pi_\theta(y^k \mid x, y^{<k})$, which are ill-defined in masked diffusion language models (dLLMs) that generate sequences in arbitrary order. **ESPO** resolves this by treating the entire completion as a single sequence-level action and replacing the intractable sequence likelihood with a length-normalized ELBO ratio regularized by a $k_2$ KL penalty.

This repository contains two main contributions built from scratch in pure PyTorch inside [`ESPO-implementation/`](ESPO-implementation/):

1. **Single-GPU Block-Diffusion ESPO:** We reimplemented ESPO and ported it to [`JetLM/SDAR-1.7B-Chat`](https://huggingface.co/JetLM/SDAR-1.7B-Chat) (block diffusion built on Qwen3-1.7B, block sizes $B \in \{4, 32\}$) using LoRA ($r=64, \alpha=64$), a custom 4-D block-causal ELBO attention mask, coupled/antithetic variance reduction, mask sharing across $\mu$ inner updates, and a leak-free cold-start SFT warm-up (`sft_sudoku.py`, `sft_countdown.py`) where the 1.7B base model cannot initially explore.
2. **CMPO (Counterfactual Mask-Branching Policy Optimization):** We designed a single-pass RL update that draws one base rollout per prompt, masks an uncertain subset of tokens $\mathcal{M}_p$ into a shared state $z_p$, samples $G$ counterfactual branches from $z_p$, and performs one gradient step using advantage-weighted cross-entropy plus exact vocabulary KL—requiring only **1 forward/backward pass per active prompt** (`~0.3–0.5s` per update, `~7–10 GB` VRAM).

## Experimental Results & Published Checkpoints

All experiments evaluate [`JetLM/SDAR-1.7B-Chat`](https://huggingface.co/JetLM/SDAR-1.7B-Chat) on three verifiable benchmarks: **4×4 Sudoku** (`n = 500`, empty-cell accuracy & exact grid solve), **Countdown** (`n = 256`, 3-number arithmetic), and **GSM8K** (`n = 1,319`, full test split). Note that ESPO and CMPO runs used different block sizes and decoding settings, so step-0 baselines differ.

### 4×4 Sudoku (`n = 500`, Empty-Cell Reward)

| Method | Result (`start -> end`) | Hugging Face Checkpoint |
| :--- | :--- | :--- |
| **SFT Warmstart + CMPO** | **`65.7% -> 83.4%`** (`50.8%` peak exact) | [`ZappY-AI/sdar-1.7b-cmpo-sudoku`](https://huggingface.co/ZappY-AI/sdar-1.7b-cmpo-sudoku) |
| **SFT Warmstart + ESPO** | `66.4% -> 68.2%` (`30.4%` exact) | [`ZappY-AI/sdar-1.7b-espo-sudoku-sft`](https://huggingface.co/ZappY-AI/sdar-1.7b-espo-sudoku-sft) |
| ESPO (Zero-SFT) | `21.7% -> 26.5%` (`0.4%` exact) | [`ZappY-AI/sdar-1.7b-espo-sudoku`](https://huggingface.co/ZappY-AI/sdar-1.7b-espo-sudoku) |
| CMPO (Zero-SFT) | `21.3% -> 24.0%` | [`ZappY-AI/sdar-1.7b-cmpo-sudoku-zerosft`](https://huggingface.co/ZappY-AI/sdar-1.7b-cmpo-sudoku-zerosft) |

### Countdown (`n = 256`) & GSM8K (`n = 1,319`)

| Benchmark | Method | Result (`start -> end`) | Hugging Face Checkpoint |
| :--- | :--- | :--- | :--- |
| **Countdown** | **ESPO (Zero-SFT)** | **`5.9% -> 48.8%`** | [`okabdul/SDAR_countdown`](https://huggingface.co/okabdul/SDAR_countdown) |
| **Countdown** | CMPO (Zero-SFT) | `10.2% -> 25.0%` (`27.0%` peak) | [`ZappY-AI/sdar-1.7b-cmpo-countdown`](https://huggingface.co/ZappY-AI/sdar-1.7b-cmpo-countdown) |
| **GSM8K** | **ESPO** | **`66.0% -> 68.6%`** | [`ZappY-AI/sdar-1.7b-espo-gsm8k`](https://huggingface.co/ZappY-AI/sdar-1.7b-espo-gsm8k) |
| **GSM8K** | CMPO | `57.5% -> 65.4%` (`66.8%` peak) | — |

## Repository Structure

```text
.
├── ESPO-implementation/       # Pure-PyTorch ESPO, CMPO, SFT warm-start, evaluation, & tests
│   ├── espo/                  # Core library (config, diffusion, loss, trainer, cmpo, tasks)
│   ├── configs/               # YAML experiment configs (countdown_sdar.yaml)
│   ├── data/                  # Bundled test sets (countdown_cd3_test.jsonl, sudoku_4x4_unique.csv)
│   ├── results/               # Saved experiment metrics & logs
│   ├── scripts/               # Setup, training, and Countdown eval shell wrappers
│   └── tests/                 # Unit tests for ESPO and CMPO
├── presentation&report/
│   ├── Report/                # Project report (report.tex / report.pdf) & qualitative PDF
│   └── [Final]_PPT__.../      # Final presentation slides (main.tex / main.pdf)
├── ESPO/                      # Official paper reference repository
├── notes/                     # Theory notes, math derivations, and compute analyses
└── papers/                    # Reference papers
```

## Setup

Run commands inside `ESPO-implementation/`. Using [`uv`](https://docs.astral.sh/uv/) with Python 3.12:

**Linux (remote/cloud GPU):**
```bash
cd ESPO-implementation
bash scripts/setup_remote.sh
```

**Windows (PowerShell):**
```powershell
cd ESPO-implementation
uv venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
.\.venv\Scripts\pytest.exe -v tests/test_espo.py tests/test_cmpo.py
```

Optional: store your `WANDB_API_KEY` in `ESPO-implementation/.env` if running with `--wandb`.

## Important Scripts & Main Commands

### Key Scripts (`ESPO-implementation/`)

| Script / File | Purpose |
| :--- | :--- |
| `train.py` | Main CLI for **ESPO** training (accepts `--config configs/*.yaml` and CLI overrides) |
| `train_cmpo.py` | Main CLI for **CMPO** counterfactual mask-branching training |
| `sft_sudoku.py` | 120-step block-diffusion cold-start SFT warm-up on the 4×4 Sudoku train split |
| `sft_countdown.py` | Cold-start block-diffusion SFT warm-up on the Countdown train split |
| `evaluate.py` | Evaluates base models, ESPO/CMPO LoRA adapters, or SFT + RL adapters across lengths |
| `configs/countdown_sdar.yaml` | Paper-aligned Countdown ESPO config for `JetLM/SDAR-1.7B-Chat` |
| `scripts/train.sh` | Convenience wrapper around `train.py --config ...` for Linux/tmux runs |
| `scripts/eval_countdown_sdar.sh` | Evaluates base or tuned `SDAR-1.7B-Chat` on the 256-problem Countdown test set |

---

### Running ESPO

**1. Countdown (YAML config or CLI override):**
```bash
# Linux (via wrapper script)
bash scripts/train.sh configs/countdown_sdar.yaml --share-masks --wandb

# Direct Python CLI (Linux or Windows)
python -u train.py --config configs/countdown_sdar.yaml --share-masks --run-name countdown_espo
```
Quick timing/smoke check (10 steps, no validation):
```bash
python -u train.py --config configs/countdown_sdar.yaml --steps 10 --eval-every 0 --no-wandb
```

**2. 4×4 Sudoku (Cold-Start SFT Warm-Up -> ESPO):**
```bash
# Step 1: 120-step SFT warmup -> saves adapter to runs/sudoku_sft_warmstart/
python -u sft_sudoku.py \
  --model JetLM/SDAR-1.7B-Chat-b32 \
  --steps 120 --gen-length 128 --block-length 32 --diffusion-steps 64 \
  --output-dir runs/sudoku_sft_warmstart

# Step 2: ESPO RL starting from the merged SFT warmup
python -u train.py \
  --task sudoku --model JetLM/SDAR-1.7B-Chat-b32 \
  --init-adapter runs/sudoku_sft_warmstart \
  --gen-length 128 --block-length 32 --diffusion-steps 64 --confidence-threshold 0.9 \
  --group-size 6 --prompts-per-step 4 --gen-batch-size 24 --micro-batch-size 4 \
  --num-iterations 2 --num-mc 1 --kl-estimator k2 --beta 0.01 --lr 3e-6 \
  --steps 500 --eval-every 50 --save-every 50 \
  --run-name sdar1.7b-sudoku-sft-espo
```

**3. GSM8K:**
```bash
python -u train.py \
  --task gsm8k --model JetLM/SDAR-1.7B-Chat-b32 \
  --gen-length 128 --block-length 32 --diffusion-steps 64 --confidence-threshold 0.9 \
  --group-size 6 --prompts-per-step 4 --gen-batch-size 24 --micro-batch-size 4 \
  --num-iterations 2 --num-mc 1 --kl-estimator k2 --beta 0.01 --lr 3e-6 \
  --steps 250 --eval-every 50 --save-every 50 \
  --run-name sdar1.7b-gsm8k-espo
```

---

### Running CMPO

**1. 4×4 Sudoku (SFT Warm-Up -> CMPO):**
```bash
# Requires runs/sudoku_sft_warmstart/ from sft_sudoku.py above
python -u train_cmpo.py \
  --task sudoku --model JetLM/SDAR-1.7B-Chat-b32 \
  --init-adapter runs/sudoku_sft_warmstart \
  --gen-length 128 --block-length 32 --diffusion-steps 64 --confidence-threshold 0.9 \
  --group-size 6 --prompts-per-step 4 --tau 0.5 --beta 0.05 --lr 3e-5 \
  --uncertainty-prob 0.7 --min-mask-frac 0.15 --max-mask-frac 0.65 \
  --steps 300 --eval-every 25 --save-every 50 \
  --run-name sdar1.7b-sudoku-sft-cmpo
```

**2. Countdown (Zero-SFT CMPO):**
```bash
python -u train_cmpo.py \
  --task countdown --model JetLM/SDAR-1.7B-Chat-b32 \
  --gen-length 256 --block-length 32 --diffusion-steps 128 --confidence-threshold 0.9 \
  --group-size 6 --prompts-per-step 4 --tau 0.5 --beta 0.05 --lr 3e-5 \
  --steps 200 --eval-every 25 --save-every 50 \
  --run-name sdar1.7b-countdown-cmpo
```

**3. GSM8K (CMPO):**
```bash
python -u train_cmpo.py \
  --task gsm8k --model JetLM/SDAR-1.7B-Chat-b32 \
  --gen-length 128 --block-length 32 --diffusion-steps 64 --confidence-threshold 0.9 \
  --group-size 6 --prompts-per-step 4 --tau 0.5 --beta 0.05 --lr 3e-5 \
  --steps 250 --eval-every 25 --save-every 50 \
  --run-name sdar1.7b-gsm8k-cmpo
```

---

### Evaluation

```bash
# Base model on Countdown (length 256)
python -u evaluate.py \
  --task countdown --model JetLM/SDAR-1.7B-Chat \
  --gen-lengths 256 --block-length 4 --steps-divisor 1 --confidence-threshold 0.9 --batch-size 64

# Single LoRA checkpoint (e.g., Countdown ESPO or GSM8K ESPO)
python -u evaluate.py \
  --task countdown --model JetLM/SDAR-1.7B-Chat \
  --adapter-path runs/countdown_espo/step_500 \
  --gen-lengths 256 --block-length 4 --steps-divisor 1 --confidence-threshold 0.9 --batch-size 64

# SFT warm-start + RL LoRA checkpoint (e.g., Sudoku SFT + ESPO / CMPO)
python -u evaluate.py \
  --task sudoku --model JetLM/SDAR-1.7B-Chat-b32 \
  --init-adapter runs/sudoku_sft_warmstart \
  --adapter-path runs/sdar1.7b-sudoku-sft-cmpo/step_300 \
  --gen-lengths 128 --block-length 32 --steps-divisor 2 --confidence-threshold 0.9 --batch-size 32
```

Each training run saves `resolved_args.yaml`, `config.json`, `metrics.jsonl`, `eval_history.jsonl`, `train.log`, and LoRA checkpoints under `runs/<run-name>/step_<N>/`.
