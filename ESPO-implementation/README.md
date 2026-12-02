# ESPO Implementation

Clean, minimal, pure-PyTorch implementation of **ESPO: ELBO-based Sequence-level Policy Optimization** ([arXiv:2512.03759](https://arxiv.org/abs/2512.03759), `ML-GSAI/ESPO`).

## Codebase Map

| File | Responsibility |
| :--- | :--- |
| `espo/config.py` | `ESPOConfig` dataclass with model, generation, RL, and optimizer settings |
| `espo/diffusion.py` | MDLM loader (`load_mdlm`), semi-autoregressive `generate`, deterministic `forward_process`, coupled MC `estimate_elbo` |
| `espo/loss.py` | Sequence-level stabilized importance ratio `espo_loss` (Eq. 7–8) and `compute_kl` (`k1`, `k2`, `k3`) |
| `espo/tasks.py` | Verifiable prompts, datasets/synthetic generators, and scorers for `sudoku`, `countdown`, and `gsm8k` |
| `espo/trainer.py` | Pure-PyTorch `ESPOTrainer` (rollout, group advantage, antithetic mask sharing, `mu` policy updates, `disable_adapter()` ref policy) |
| `train.py` | CLI for ESPO RL fine-tuning (`--config configs/*.yaml`, CLI flags override) |
| `configs/` | YAML hyperparameter files (`countdown_sdar.yaml`) |
| `scripts/` | Remote setup, `train.sh` launcher, Countdown eval |
| `evaluate.py` | CLI for evaluating base or ESPO-tuned checkpoints across sequence lengths |
| `tests/test_espo.py` | Unit tests for forward masking, coupled ELBO edge cases, KL estimators, loss, and task verifiers |

## Published Checkpoints (Hugging Face)

Base backbone: [`JetLM/SDAR-1.7B-Chat`](https://huggingface.co/JetLM/SDAR-1.7B-Chat) (LoRA adapters, $r=64, \alpha=64$).

### 4x4 Sudoku (Empty-Cell Reward)

| Method | Result | Hugging Face Repo |
| :--- | :--- | :--- |
| SFT Warmstart + CMPO | `65.7% -> 83.4%` | [`ZappY-AI/sdar-1.7b-cmpo-sudoku`](https://huggingface.co/ZappY-AI/sdar-1.7b-cmpo-sudoku) |
| SFT Warmstart + ESPO | `66.4% -> 68.2%` | [`ZappY-AI/sdar-1.7b-espo-sudoku-sft`](https://huggingface.co/ZappY-AI/sdar-1.7b-espo-sudoku-sft) |
| ESPO (Zero-SFT) | `21.7% -> 26.5%` | [`ZappY-AI/sdar-1.7b-espo-sudoku`](https://huggingface.co/ZappY-AI/sdar-1.7b-espo-sudoku) |
| CMPO (Zero-SFT) | `21.3% -> 24.0%` | [`ZappY-AI/sdar-1.7b-cmpo-sudoku-zerosft`](https://huggingface.co/ZappY-AI/sdar-1.7b-cmpo-sudoku-zerosft) |

### Countdown

| Method | Result | Hugging Face Repo |
| :--- | :--- | :--- |
| ESPO (Zero-SFT) | `5.9% -> 48.8%` | `TODO` |
| CMPO (Zero-SFT) | `10.2% -> 25.0%` | [`ZappY-AI/sdar-1.7b-cmpo-countdown`](https://huggingface.co/ZappY-AI/sdar-1.7b-cmpo-countdown) |

### GSM8K

| Method | Result | Hugging Face Repo |
| :--- | :--- | :--- |
| ESPO | `66.0% -> 68.6%` | [`ZappY-AI/sdar-1.7b-espo-gsm8k`](https://huggingface.co/ZappY-AI/sdar-1.7b-espo-gsm8k) |
| CMPO | `57.5% -> 65.4%` | — |

## Hardware & Model Selection

- **Detected machine**: NVIDIA GeForce RTX 5060 Ti (**16 GB VRAM**, Blackwell `sm_120`), **32 GB RAM**, Windows.
- **Why not `LLaDA-8B-Instruct`?**: `LLaDA-8B-Instruct` requires ~16 GB just for BF16 weights plus ~5.4 GB for LoRA $r=128$ and Adam states (~21.5 GB before activations), so it cannot run faithfully on a 16 GB GPU without 4-bit quantization (which introduces quantization noise into ELBO likelihood ratios).
- **Recommended default model**: `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1`
  - ~0.6B parameters (~1.2 GB in BF16), pure full-sequence bidirectional Masked Diffusion LM (`AutoModelForMaskedLM`, unshifted logits, `<|mask|>` mask token), instruction-tuned on `tulu-3`, `smoltalk`, and `opc-sft`.
  - Fits comfortably in 16 GB VRAM (~4–6 GB peak with BF16 + LoRA + coupled `M=2` ELBO + gradient checkpointing) and runs ~10–15x faster than 8B dLLMs.
- **Secondary small option (for code tasks)**: `dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-mdlm-v0.1` (~0.5B MDLM).

## Setup (uv + CUDA 12.8 for RTX 5060 Ti)

```powershell
cd ESPO-implementation
uv venv --python 3.12
.\.venv\Scripts\python.exe -m pip --version # optional check
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -e .
```

Run unit tests:

```powershell
.\.venv\Scripts\pytest.exe -v tests/test_espo.py
```

## Remote Linux GPU (SSH): Countdown with `JetLM/SDAR-1.7B-Chat`

```bash
# on the remote machine
git clone https://github.com/AK3847/Diffusion_project.git   # no --recursive needed; data is bundled
cd Diffusion_project/ESPO-implementation
export HF_HOME=/path/to/big/disk/hf_cache                  # optional
bash scripts/setup_remote.sh                                # uv venv + torch (cu128) + deps + unit tests
# older driver?  TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 bash scripts/setup_remote.sh

echo 'WANDB_API_KEY=<key>' > .env                            # for W&B logging (git-ignored)

tmux new -s espo                                            # survives SSH disconnects (Ctrl-b d to detach)
bash scripts/eval_countdown_sdar.sh                         # base model on the 256-problem test set
bash scripts/train.sh configs/countdown_sdar.yaml           # ESPO training
ADAPTER=runs/<run>/step_500 bash scripts/eval_countdown_sdar.sh
```

### Hyperparameters live in a YAML config

`configs/countdown_sdar.yaml` holds every training setting (keys = `train.py` flag names with `_`),
annotated with the paper's values. Edit it, or copy it to a new file per experiment. Any flag passed
after the config overrides it:

```bash
bash scripts/train.sh configs/countdown_sdar.yaml --steps 10 --eval-every 0 --no-wandb   # timing test
bash scripts/train.sh configs/countdown_sdar.yaml --num-iterations 8 --run-name mu8
GPU=1 bash scripts/train.sh configs/my_experiment.yaml
```

Booleans are `true`/`false` in YAML and `--flag` / `--no-flag` on the CLI. Unknown keys are rejected.
Each run writes to `runs/<run_name>/`: `train.log`, `resolved_args.yaml` (the exact merged settings),
`metrics.jsonl`, `eval_history.jsonl`, and LoRA adapters in `step_N/`. If memory is tight, lower
`gen_batch_size`, `micro_batch_size`, `eval_batch_size`.

**Countdown data = ESPO paper**: training prompts from `Jiayi-Pan/Countdown-Tasks-3to4` (train split,
3-number problems), test on `data/countdown_cd3_test.jsonl` (256 problems, copied from
`ESPO/dataset/`). Prompt text and reward (1.0 correct / 0.1 has `<answer>` / 0.0) match the ESPO repo.

**SDAR specifics** (auto-enabled when the model name contains `sdar`): loaded as native
`Qwen3ForCausalLM` (no `flash-attn` needed), block diffusion with block length 4 (SDAR's training
block size), block-causal prompt attention with the prompt padded to a multiple of the block length,
exact block KV cache, and per-row stopping at `<|endoftext|>` / `<|im_end|>`.

## Workflow: Base Eval -> ESPO Fine-Tuning -> Tuned Eval

1. **Evaluate Base Model** (e.g., 4x4 Sudoku at lengths 64 and 128, or GSM8K at length 128):
```powershell
.\.venv\Scripts\python.exe evaluate.py --task sudoku --num-samples 100 --gen-lengths 64 128
```

2. **Fine-Tune with ESPO** (using $k_2$ KL, coupled sampling, $M=1$, $\mu=2$, ~3–5 GB VRAM):
```powershell
.\.venv\Scripts\python.exe train.py --task sudoku --gen-length 64 --diffusion-steps 32 --steps 200 --output-dir runs/sudoku_k2
```

3. **Evaluate Fine-Tuned Model**:
```powershell
.\.venv\Scripts\python.exe evaluate.py --task sudoku --adapter-path runs/sudoku_k2/step_200 --num-samples 100 --gen-lengths 64 128
```
