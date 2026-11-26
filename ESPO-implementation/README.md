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
| `train.py` | CLI for ESPO RL fine-tuning |
| `evaluate.py` | CLI for evaluating base or ESPO-tuned checkpoints across sequence lengths |
| `tests/test_espo.py` | Unit tests for forward masking, coupled ELBO edge cases, KL estimators, loss, and task verifiers |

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
