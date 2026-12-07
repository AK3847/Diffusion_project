# Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective

Pure-PyTorch implementation of **ESPO: ELBO-based Sequence-level Policy Optimization** ([arXiv:2512.03759](https://arxiv.org/abs/2512.03759), `ML-GSAI/ESPO`) ported to single-GPU block-diffusion models (`JetLM/SDAR-1.7B-Chat`), alongside our single-pass **CMPO** (*Counterfactual Mask-Branching Policy Optimization*) extension and cold-start SFT warm-up utilities.

## Codebase Map

| File | Responsibility |
| :--- | :--- |
| `espo/config.py` | `ESPOConfig` dataclass with model, generation, RL, and optimizer settings |
| `espo/diffusion.py` | MDLM / SDAR loader (`load_mdlm`), KV-cached block-diffusion `generate`, coupled MC `estimate_elbo`, and 4-D block-causal ELBO masks |
| `espo/loss.py` | Length-normalized sequence-level importance ratio `espo_loss` and `compute_kl` (`k1`, `k2`, `k3`) |
| `espo/trainer.py` | `ESPOTrainer` (rollouts, group advantage, antithetic mask sharing, $\mu$ inner updates, `disable_adapter()` reference policy) |
| `espo/cmpo.py` | `CMPOConfig` and `CMPOTrainer` (base rollout, uncertainty masking, counterfactual branching, single-pass update + exact vocabulary KL) |
| `espo/tasks.py` | Prompts, dataset loaders/generators, and verifiable scorers for `sudoku`, `countdown`, and `gsm8k` |
| `train.py` | CLI entrypoint for **ESPO** (`--config configs/*.yaml` + CLI overrides) |
| `train_cmpo.py` | CLI entrypoint for **CMPO** fine-tuning |
| `sft_sudoku.py` | 120-step block-diffusion cold-start SFT warm-up on the 4×4 Sudoku train split |
| `sft_countdown.py` | Cold-start block-diffusion SFT warm-up on the Countdown train split |
| `evaluate.py` | CLI for evaluating base, SFT, ESPO, or CMPO checkpoints across generation lengths |
| `configs/` | YAML hyperparameter files (`countdown_sdar.yaml`) |
| `scripts/` | `setup_remote.sh`, `train.sh` launcher, `eval_countdown_sdar.sh` |
| `tests/` | Unit tests (`test_espo.py`, `test_cmpo.py`) |

## Published Checkpoints (Hugging Face)

Base backbone: [`JetLM/SDAR-1.7B-Chat`](https://huggingface.co/JetLM/SDAR-1.7B-Chat) (LoRA adapters, $r=64, \alpha=64$).

### 4×4 Sudoku (Empty-Cell Reward, `n = 500`)

| Method | Result (`start -> end`) | Hugging Face Repo |
| :--- | :--- | :--- |
| SFT Warmstart + CMPO | **`65.7% -> 83.4%`** (`50.8%` peak exact) | [`ZappY-AI/sdar-1.7b-cmpo-sudoku`](https://huggingface.co/ZappY-AI/sdar-1.7b-cmpo-sudoku) |
| SFT Warmstart + ESPO | `66.4% -> 68.2%` (`30.4%` exact) | [`ZappY-AI/sdar-1.7b-espo-sudoku-sft`](https://huggingface.co/ZappY-AI/sdar-1.7b-espo-sudoku-sft) |
| ESPO (Zero-SFT) | `21.7% -> 26.5%` | [`ZappY-AI/sdar-1.7b-espo-sudoku`](https://huggingface.co/ZappY-AI/sdar-1.7b-espo-sudoku) |
| CMPO (Zero-SFT) | `21.3% -> 24.0%` | [`ZappY-AI/sdar-1.7b-cmpo-sudoku-zerosft`](https://huggingface.co/ZappY-AI/sdar-1.7b-cmpo-sudoku-zerosft) |

### Countdown (`n = 256`) & GSM8K (`n = 1,319`)

| Benchmark | Method | Result (`start -> end`) | Hugging Face Repo |
| :--- | :--- | :--- | :--- |
| Countdown | **ESPO (Zero-SFT)** | **`5.9% -> 48.8%`** | [`okabdul/SDAR_countdown`](https://huggingface.co/okabdul/SDAR_countdown) |
| Countdown | CMPO (Zero-SFT) | `10.2% -> 25.0%` (`27.0%` peak) | [`ZappY-AI/sdar-1.7b-cmpo-countdown`](https://huggingface.co/ZappY-AI/sdar-1.7b-cmpo-countdown) |
| GSM8K | **ESPO** | **`66.0% -> 68.6%`** | [`ZappY-AI/sdar-1.7b-espo-gsm8k`](https://huggingface.co/ZappY-AI/sdar-1.7b-espo-gsm8k) |
| GSM8K | CMPO | `57.5% -> 65.4%` (`66.8%` peak) | — |

## Setup

**Windows (PowerShell + CUDA 12.8):**
```powershell
uv venv --python 3.12
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
.\.venv\Scripts\pytest.exe -v tests/test_espo.py tests/test_cmpo.py
```

**Linux (remote GPU):**
```bash
bash scripts/setup_remote.sh   # creates .venv, installs CUDA torch + deps, runs unit tests
# older CUDA driver?  TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 bash scripts/setup_remote.sh
```

Store `WANDB_API_KEY=<key>` in `.env` (git-ignored) to enable `--wandb`.

## Main Commands

### 1. ESPO Training (`train.py`)

**Countdown** (YAML config in `configs/countdown_sdar.yaml`; CLI flags override YAML keys):
```bash
bash scripts/train.sh configs/countdown_sdar.yaml --share-masks          # Linux (with tmux recommended)
python -u train.py --config configs/countdown_sdar.yaml --share-masks   # Direct CLI (Linux/Windows)
python -u train.py --config configs/countdown_sdar.yaml --steps 10 --eval-every 0 --no-wandb   # quick timing check
```

**4×4 Sudoku (SFT warm-up -> ESPO):**
```bash
python -u sft_sudoku.py --model JetLM/SDAR-1.7B-Chat-b32 --steps 120 --gen-length 128 --block-length 32 --diffusion-steps 64 --output-dir runs/sudoku_sft_warmstart
python -u train.py --task sudoku --model JetLM/SDAR-1.7B-Chat-b32 --init-adapter runs/sudoku_sft_warmstart --gen-length 128 --block-length 32 --diffusion-steps 64 --group-size 6 --prompts-per-step 4 --gen-batch-size 24 --micro-batch-size 4 --num-iterations 2 --num-mc 1 --beta 0.01 --lr 3e-6 --steps 500 --eval-every 50 --save-every 50 --run-name sdar1.7b-sudoku-sft-espo
```

**GSM8K:**
```bash
python -u train.py --task gsm8k --model JetLM/SDAR-1.7B-Chat-b32 --gen-length 128 --block-length 32 --diffusion-steps 64 --group-size 6 --prompts-per-step 4 --gen-batch-size 24 --micro-batch-size 4 --num-iterations 2 --num-mc 1 --beta 0.01 --lr 3e-6 --steps 250 --eval-every 50 --save-every 50 --run-name sdar1.7b-gsm8k-espo
```

### 2. CMPO Training (`train_cmpo.py`)

**4×4 Sudoku (SFT warm-up -> CMPO):**
```bash
python -u train_cmpo.py --task sudoku --model JetLM/SDAR-1.7B-Chat-b32 --init-adapter runs/sudoku_sft_warmstart --gen-length 128 --block-length 32 --diffusion-steps 64 --group-size 6 --prompts-per-step 4 --tau 0.5 --beta 0.05 --lr 3e-5 --steps 300 --eval-every 25 --save-every 50 --run-name sdar1.7b-sudoku-sft-cmpo
```

**Countdown / GSM8K:**
```bash
python -u train_cmpo.py --task countdown --model JetLM/SDAR-1.7B-Chat-b32 --gen-length 256 --block-length 32 --diffusion-steps 128 --group-size 6 --prompts-per-step 4 --tau 0.5 --beta 0.05 --lr 3e-5 --steps 200 --eval-every 25 --save-every 50 --run-name sdar1.7b-countdown-cmpo
python -u train_cmpo.py --task gsm8k --model JetLM/SDAR-1.7B-Chat-b32 --gen-length 128 --block-length 32 --diffusion-steps 64 --group-size 6 --prompts-per-step 4 --tau 0.5 --beta 0.05 --lr 3e-5 --steps 250 --eval-every 25 --save-every 50 --run-name sdar1.7b-gsm8k-cmpo
```

### 3. Evaluation (`evaluate.py`)

```bash
# Base or single adapter on Countdown
bash scripts/eval_countdown_sdar.sh
ADAPTER=runs/countdown_espo/step_500 bash scripts/eval_countdown_sdar.sh

# SFT warmstart + RL adapter on 4x4 Sudoku
python -u evaluate.py --task sudoku --model JetLM/SDAR-1.7B-Chat-b32 --init-adapter runs/sudoku_sft_warmstart --adapter-path runs/sdar1.7b-sudoku-sft-cmpo/step_300 --gen-lengths 128 --block-length 32 --steps-divisor 2 --confidence-threshold 0.9 --batch-size 32
```

## Notes

- **Outputs per run (`runs/<run_name>/`):** `train.log`, `resolved_args.yaml`, `config.json`, `metrics.jsonl`, `eval_history.jsonl`, and LoRA weights under `step_<N>/`.
- **YAML overrides:** `configs/*.yaml` keys match `train.py` flags with `_` instead of `-`; booleans take `true`/`false` in YAML and `--flag` / `--no-flag` on the CLI.
- **Countdown benchmark data:** training prompts load from `Jiayi-Pan/Countdown-Tasks-3to4` (3-number subset), and testing uses the bundled `data/countdown_cd3_test.jsonl` (256 problems, matching `ESPO/dataset/`).
- **SDAR auto-configuration:** passing an `SDAR` model automatically enables native `Qwen3ForCausalLM` loading (no `flash-attn` required), block-causal attention masks, exact block KV cache, and `<|endoftext|>`/`<|im_end|>` row stopping.
