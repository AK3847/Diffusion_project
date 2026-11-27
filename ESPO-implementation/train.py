"""CLI entrypoint for ESPO fine-tuning on a Masked Diffusion LM."""

import argparse
import dataclasses
import json
import os
import random

import numpy as np
import torch

from espo import ESPOConfig, ESPOTrainer, load_mdlm
from espo.tasks import load_task


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Masked Diffusion LM with ESPO.")
    p.add_argument("--task", type=str, default="sudoku", choices=["sudoku", "countdown", "gsm8k"])
    p.add_argument("--model", type=str, default=ESPOConfig.model_name)
    p.add_argument("--block-diffusion", action="store_true", help="Enable block-diffusion generation & ELBO (auto-enabled for SDAR models).")
    p.add_argument("--enable-thinking", action="store_true", help="Enable chat template thinking mode (auto-enabled for SDAR models).")
    p.add_argument("--shift-logits", action="store_true", help="Set for Dream-style shifted logits.")
    p.add_argument("--data-path", type=str, default=None, help="Optional local test-set path (sudoku CSV / countdown jsonl).")
    p.add_argument("--num-train-samples", type=int, default=None, help="Cap on training prompts (default: 2000 for sudoku, full dataset otherwise).")

    # Generation & RL
    p.add_argument("--gen-length", type=int, default=ESPOConfig.gen_length)
    p.add_argument("--diffusion-steps", type=int, default=ESPOConfig.diffusion_steps)
    p.add_argument("--block-length", type=int, default=None, help="Default: 4 for SDAR models (their training block size), else 32.")
    p.add_argument("--no-prefix-cache", action="store_true", help="Disable Fast-dLLM v1 PrefixCache.")
    p.add_argument("--confidence-threshold", type=float, default=ESPOConfig.confidence_threshold, help="Fast-dLLM v1 parallel threshold (<=0 to disable).")
    p.add_argument("--group-size", type=int, default=ESPOConfig.group_size)
    p.add_argument("--num-iterations", type=int, default=ESPOConfig.num_iterations)
    p.add_argument("--num-mc", type=int, default=ESPOConfig.num_mc)
    p.add_argument("--no-coupled", action="store_true", help="Disable coupled complementary masking.")
    p.add_argument("--kl-estimator", type=str, default="k2", choices=["k1", "k2", "k3"])
    p.add_argument("--beta", type=float, default=ESPOConfig.beta)
    p.add_argument("--clip-eps", type=float, default=ESPOConfig.clip_eps)

    # Optimization & LoRA
    p.add_argument("--steps", type=int, default=ESPOConfig.total_steps)
    p.add_argument("--prompts-per-step", type=int, default=ESPOConfig.prompts_per_step)
    p.add_argument("--gen-batch-size", type=int, default=ESPOConfig.gen_batch_size)
    p.add_argument("--micro-batch-size", type=int, default=ESPOConfig.micro_batch_size)
    p.add_argument("--lr", type=float, default=ESPOConfig.lr)
    p.add_argument("--weight-decay", type=float, default=ESPOConfig.weight_decay)
    p.add_argument("--max-grad-norm", type=float, default=ESPOConfig.max_grad_norm)
    p.add_argument("--train-temperature", type=float, default=ESPOConfig.train_temperature)
    p.add_argument("--no-lora", action="store_true", help="Full parameter fine-tuning instead of LoRA.")
    p.add_argument("--lora-r", type=int, default=ESPOConfig.lora_r)
    p.add_argument("--lora-alpha", type=int, default=ESPOConfig.lora_alpha)
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing.")
    p.add_argument("--save-every", type=int, default=ESPOConfig.save_every)
    p.add_argument("--eval-every", type=int, default=ESPOConfig.eval_every, help="Run full validation + print sample generations every N steps (0 = base & final only).")
    p.add_argument("--eval-samples", type=int, default=None, help="Validation sample cap (default: full test split).")
    p.add_argument("--eval-batch-size", type=int, default=ESPOConfig.eval_batch_size, help="Batch size for validation generation.")
    p.add_argument("--eval-preview-count", type=int, default=ESPOConfig.eval_preview_count)
    p.add_argument("--no-eval", action="store_true", help="Skip base and periodic validation entirely.")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging.")
    p.add_argument("--wandb-project", type=str, default=ESPOConfig.wandb_project)
    p.add_argument("--wandb-run-name", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output_dir = args.output_dir or os.path.join("runs", f"{args.task}_{args.kl_estimator}")
    eval_samples = args.eval_samples if (args.eval_samples and args.eval_samples > 0) else None
    is_sdar = "sdar" in args.model.lower()
    block_length = args.block_length if args.block_length is not None else (4 if is_sdar else ESPOConfig.block_length)
    cfg = ESPOConfig(
        model_name=args.model,
        block_diffusion=args.block_diffusion or is_sdar,
        enable_thinking=args.enable_thinking or is_sdar,
        shift_logits=args.shift_logits,
        use_lora=not args.no_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        gradient_checkpointing=not args.no_grad_ckpt,
        gen_length=args.gen_length,
        diffusion_steps=args.diffusion_steps,
        block_length=block_length,
        use_prefix_cache=not args.no_prefix_cache,
        confidence_threshold=args.confidence_threshold if (args.confidence_threshold and args.confidence_threshold > 0) else None,
        group_size=args.group_size,
        num_iterations=args.num_iterations,
        num_mc=args.num_mc,
        coupled_sampling=not args.no_coupled,
        kl_estimator=args.kl_estimator,
        beta=args.beta,
        clip_eps=args.clip_eps,
        total_steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        gen_batch_size=args.gen_batch_size,
        micro_batch_size=args.micro_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        train_temperature=args.train_temperature,
        save_every=args.save_every,
        eval_every=args.eval_every,
        eval_samples=eval_samples,
        eval_batch_size=args.eval_batch_size,
        eval_preview_count=args.eval_preview_count,
        output_dir=output_dir,
        seed=args.seed,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.float32
    print(
        f"Loading {cfg.model_name} on {device} ({dtype}) | LoRA={cfg.use_lora} | KL={cfg.kl_estimator} | "
        f"block_diffusion={cfg.block_diffusion} | block_length={cfg.block_length}"
    )

    model, tokenizer, mask_id = load_mdlm(
        model_name=cfg.model_name,
        device=device,
        dtype=dtype,
        use_lora=cfg.use_lora,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_target_modules=cfg.lora_target_modules,
        gradient_checkpointing=cfg.gradient_checkpointing,
    )

    dataset = load_task(
        args.task,
        split="train",
        num_samples=args.num_train_samples,
        seed=args.seed,
        data_path=args.data_path,
    )
    print(f"Loaded {len(dataset)} training samples for task '{args.task}'.")

    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(os.path.join(cfg.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)

    val_dataset = None
    if not args.no_eval:
        val_dataset = load_task(
            args.task,
            split="test",
            num_samples=eval_samples,
            seed=args.seed,
            data_path=args.data_path,
        )
        print(f"Loaded {len(val_dataset)} validation samples for task '{args.task}' (base eval + every {cfg.eval_every} steps).")

    trainer = ESPOTrainer(
        model=model,
        tokenizer=tokenizer,
        mask_token_id=mask_id,
        task_name=args.task,
        config=cfg,
    )
    trainer.train(dataset, val_dataset=val_dataset)
    print(f"Training complete. Checkpoints and metrics saved to: {cfg.output_dir}")


if __name__ == "__main__":
    main()
