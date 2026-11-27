# ESPO on Countdown with SDAR-1.7B-Chat — run `countdown_sdar_l2`

**Result:** test accuracy on the paper's 256-problem Countdown set went from **5.9% → 48.8%** (15 → 125 problems) after 500 ESPO steps, in **6.8 GPU-hours on one RTX 5090**. Accuracy was still rising at the end of training.

- **LoRA adapter (step 500):** [okabdul/SDAR_countdown/step_500](https://huggingface.co/okabdul/SDAR_countdown/tree/main/step_500) on Hugging Face. Load it on top of `JetLM/SDAR-1.7B-Chat`.
- **Training curves:** W&B run [`countdown_sdar_l2`](https://forge.coreweave.com/wandb/okabdulK/espo/runs/ttdrcw05) (project [`espo`](https://forge.coreweave.com/wandb/okabdulK/espo))
- **Raw logs:** [`results/countdown_sdar_l2/`](results/countdown_sdar_l2/) (`metrics.jsonl`, `eval_history.jsonl`, `config.json`, `base_eval.json`)

## Setup

| | This run | ESPO paper (Countdown) |
|---|---|---|
| Model | `JetLM/SDAR-1.7B-Chat` (block diffusion, block 4) + LoRA r64/α64 | LLaDA-8B-Instruct + LoRA r128/α64 |
| Data | `Jiayi-Pan/Countdown-Tasks-3to4`, 3-number subset (240,632 train prompts); test = `countdown_cd3_test.jsonl` (256) | same |
| Prompt / reward | paper's prompt; 1.0 correct, 0.1 `<answer>` present but wrong, 0 otherwise | same |
| Rollouts / step | 16 prompts × 6 = 96, length 256, temp 1.0, confidence-threshold decoding (τ = 0.9) | 96, length 256, temp 1.0, 128 fixed steps |
| μ (updates per batch) | **2** | 8 |
| M (MC masks) | 1, coupled | 2, coupled |
| Masks across μ updates | **shared (L2)** | fresh per update |
| β (k2 KL), clip ε, lr | 3e-3, 0.2, 3e-6 (constant) | 3e-3, 0 (script), 3e-6 |
| Hardware | 1 × RTX 5090 32 GB | 8 GPUs |

Validation: greedy decoding (temperature 0), generation length 256, full test set, every 50 steps. **Accuracy** = the expression uses each number exactly once and evaluates to the target (ESPO's rule).

## Test-set results

| Step | 0 | 50 | 100 | 150 | 200 | 250 | 300 | 350 | 400 | 450 | 500 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy (%) | 5.9 | 25.4 | 28.9 | 29.7 | 32.4 | 33.2 | 34.0 | 35.9 | 37.1 | 43.4 | **48.8** |
| Reward | 0.093 | 0.313 | 0.358 | 0.366 | 0.392 | 0.399 | 0.405 | 0.422 | 0.434 | 0.490 | 0.539 |
| Eval time (s) | 44.1 | 43.8 | 33.4 | 28.3 | 27.2 | 20.0 | 29.5 | 25.0 | 24.9 | 19.0 | 16.4 |

With n = 256, one evaluation has a standard error of about ±3 points near 50% accuracy, so individual jumps are noisy, but the trend is clear.

## Observations

1. **Phase 1 (steps 0–50): learning to finish.** From reward = accuracy + 0.1 × (tagged but wrong), about **60% of base-model answers had no `<answer>` tag**: the model's reasoning ran past 256 tokens. By step 500, reward − accuracy = 0.051, so ~51% are tagged-but-wrong plus 49% correct: **essentially every answer now reaches `<answer>`**. Most of the first +20 points came from this.
2. **Phase 2 (steps 50–400): slow arithmetic gains**, about +3 points per 100 steps.
3. **Phase 3 (steps 400–500): acceleration**, +11.7 points in 100 steps. The run ended while still improving, so it is **not converged**.
4. **Shorter answers.** Eval time fell from 44 s to 16 s and rollout generation time from 15.6 s to 12.8 s per step. Block diffusion stops each row at its end token, so this reflects shorter completions.
5. **Training metrics track the eval** (96 sampled training rollouts, temperature 1.0; 50-step averages):

   | Steps | 1–50 | 51–100 | 101–200 | 201–300 | 301–400 | 401–450 | 451–500 |
   |---|---|---|---|---|---|---|---|
   | Train reward | 0.154 | 0.221 | 0.255 | 0.282 | 0.314 | 0.342 | 0.353 |
   | Train accuracy | 9.1% | 14.3% | 17.6% | 20.5% | 24.0% | 27.2% | 28.3% |

   Train accuracy is lower than test accuracy because rollouts are sampled at temperature 1.0 while the eval is greedy.
6. **Stable optimization.** Median KL (k2, per token) was 0.06, with 5 transient spikes above 0.5 (largest 7.1 at step 13, with grad-norm 1.28). All recovered within a step. Gradient norms stayed at 0.03–0.07 against a clip of 0.2. Peak VRAM was a steady 26 GB.
7. **The PPO clip was essentially never active.** `clip_frac` > 0 at only 1 of 500 steps. With μ = 2 and lr = 3e-6, the policy moves too little between the two updates for the ratio to leave [0.8, 1.2]. Every update is effectively unclipped, which suggests the learning rate (or μ) could be raised.

## Compute

| Phase (per step, mean) | Time | Share |
|---|---|---|
| Rollout generation (96 completions) | 12.8–15.6 s | ~30% |
| Reference ELBO, no grad (once per batch with L2) | 3.0 s | ~6% |
| 2 policy updates (ELBO forward + backward) | 31.4 s | ~64% |
| **Total** | **~49 s** | |

- **500 steps took 6.8 h**, plus 11 evaluations (~5 min).
- Changes that brought the step time from ~208 s (paper-like μ = 8 timing test) to ~49 s: **μ 8 → 2** (the bulk), larger generation and micro batches (96 / 24), and **L2 shared masks**. In the first steps, L2 measured 57.7 s → 50.0 s per step (−13%) at otherwise identical settings: no-grad ELBO passes per step went from 3 to 1.
- Policy updates now dominate (64%). Further savings must come from the training passes: prompt reuse (L5), cheaper reference (L3), or fewer, longer-lived batches.

## Caveats

- **Not a replication of the paper's numbers.** Different model (SDAR-1.7B vs LLaDA-8B), μ = 2 instead of 8, M = 1 instead of 2, and threshold decoding instead of a fixed step schedule. Compare trends, not absolute accuracy.
- **No baseline without L2 yet.** This run shows that ESPO with shared masks learns. It does not show that shared masks match per-update masks in quality. That needs the same config without `--share-masks`, compared on accuracy against wall-clock time.
- One seed and one evaluation per checkpoint (±3 points).
- Evaluated only at generation length 256. The paper also reports 128 and 512.

## Next steps

1. Evaluate `step_500` at lengths 128 / 256 / 512 (`ADAPTER=runs/countdown_sdar_l2/step_500 bash scripts/eval_countdown_sdar.sh`).
2. Run the **no-L2 baseline** (same config, `share_masks: false`) for the L2 ablation.
3. **Train longer** (1000–1500 steps), since accuracy was still climbing. This needs a fresh run or warm-start support from `step_500`.
4. Try **μ = 8 with L2** (closer to the paper; expected ~100 s/step) and/or a **higher learning rate** (e.g. 1e-5), given the inactive clip.
