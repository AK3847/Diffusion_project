"""CLI entrypoint for CMPO (Counterfactual Mask-Branching Policy Optimization) fine-tuning."""

import argparse
import dataclasses
from datetime import datetime
import json
import os
import random

import numpy as np
import torch
import yaml

from espo import CMPOConfig, CMPOTrainer, load_mdlm
from espo.tasks import load_task

BOOL = argparse.BooleanOptionalAction


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a Masked Diffusion LM with CMPO.")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config file.")

    # Task & model
    p.add_argument("--task", type=str, default="sudoku", choices=["sudoku", "countdown", "gsm8k"])
    p.add_argument("--model", type=str, default=CMPOConfig.model_name)
    p.add_argument("--block-diffusion", action=BOOL, default=False)
    p.add_argument("--enable-thinking", action=BOOL, default=False)
    p.add_argument("--shift-logits", action=BOOL, default=False)
    p.add_argument("--data-path", type=str, default=None)
    p.add_argument("--num-train-samples", type=int, default=None)

    # Generation
    p.add_argument("--gen-length", type=int, default=CMPOConfig.gen_length)
    p.add_argument("--diffusion-steps", type=int, default=CMPOConfig.diffusion_steps)
    p.add_argument("--block-length", type=int, default=None)
    p.add_argument("--prefix-cache", action=BOOL, default=CMPOConfig.use_prefix_cache)
    p.add_argument("--confidence-threshold", type=float, default=CMPOConfig.confidence_threshold)
    p.add_argument("--train-temperature", type=float, default=CMPOConfig.train_temperature)
    p.add_argument("--eval-temperature", type=float, default=CMPOConfig.eval_temperature)

    # CMPO objective
    p.add_argument("--group-size", type=int, default=CMPOConfig.group_size)
    p.add_argument("--loss-mode", type=str, default=CMPOConfig.loss_mode, choices=["v3", "v1"])
    p.add_argument("--tau", type=float, default=CMPOConfig.tau)
    p.add_argument("--beta", type=float, default=CMPOConfig.beta)
    p.add_argument("--uncertainty-prob", type=float, default=CMPOConfig.uncertainty_prob)
    p.add_argument("--min-mask-frac", type=float, default=CMPOConfig.min_mask_frac)
    p.add_argument("--max-mask-frac", type=float, default=CMPOConfig.max_mask_frac)

    # Optimization & LoRA
    p.add_argument("--steps", type=int, default=CMPOConfig.total_steps)
    p.add_argument("--prompts-per-step", type=int, default=CMPOConfig.prompts_per_step)
    p.add_argument("--lr", type=float, default=CMPOConfig.lr)
    p.add_argument("--weight-decay", type=float, default=CMPOConfig.weight_decay)
    p.add_argument("--max-grad-norm", type=float, default=CMPOConfig.max_grad_norm)
    p.add_argument("--lora", action=BOOL, default=CMPOConfig.use_lora)
    p.add_argument("--lora-r", type=int, default=CMPOConfig.lora_r)
    p.add_argument("--lora-alpha", type=int, default=CMPOConfig.lora_alpha)
    p.add_argument("--grad-ckpt", action=BOOL, default=CMPOConfig.gradient_checkpointing)
    p.add_argument("--init-adapter", type=str, default=None)
    p.add_argument("--seed", type=int, default=CMPOConfig.seed)

    # Evaluation, checkpoints, logging
    p.add_argument("--eval", action=BOOL, default=True)
    p.add_argument("--eval-every", type=int, default=CMPOConfig.eval_every)
    p.add_argument("--eval-samples", type=int, default=None)
    p.add_argument("--eval-batch-size", type=int, default=CMPOConfig.eval_batch_size)
    p.add_argument("--eval-preview-count", type=int, default=CMPOConfig.eval_preview_count)
    p.add_argument("--save-every", type=int, default=CMPOConfig.save_every)
    p.add_argument("--keep-local-checkpoints", type=int, default=CMPOConfig.keep_local_checkpoints)
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--wandb", action=BOOL, default=False)
    p.add_argument("--wandb-project", type=str, default=CMPOConfig.wandb_project)
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--hf-repo-id", type=str, default=None)
    return p


def parse_args() -> argparse.Namespace:
    parser = build_parser()
    pre, _ = parser.parse_known_args()
    if pre.config:
        with open(pre.config, "r", encoding="utf-8") as f:
            file_cfg = yaml.safe_load(f) or {}
        if not isinstance(file_cfg, dict):
            parser.error(f"{pre.config} must contain a YAML mapping.")
        actions = {a.dest: a for a in parser._actions}
        normalized = {str(k).replace("-", "_"): v for k, v in file_cfg.items()}
        unknown = sorted(k for k in normalized if k not in actions or k in ("help", "config"))
        if unknown:
            parser.error(f"Unknown key(s) in {pre.config}: {', '.join(unknown)}")
        for key, val in normalized.items():
            act = actions[key]
            if val is not None and act.type is not None and not isinstance(val, bool):
                val = act.type(val)
            normalized[key] = val
        parser.set_defaults(**normalized)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"cmpo_{args.task}_{stamp}"
    output_dir = args.output_dir or os.path.join("runs", run_name)
    os.makedirs(output_dir, exist_ok=True)

    resolved = {k: v for k, v in vars(args).items() if k != "config"}
    resolved.update(run_name=run_name, output_dir=output_dir, config_file=args.config)
    with open(os.path.join(output_dir, "resolved_args.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)
    print(f"Run '{run_name}' -> {output_dir}")

    if args.wandb_entity:
        os.environ.setdefault("WANDB_ENTITY", args.wandb_entity)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    eval_samples = args.eval_samples if (args.eval_samples and args.eval_samples > 0) else None
    is_sdar = "sdar" in args.model.lower()
    block_length = args.block_length if args.block_length is not None else (4 if is_sdar else CMPOConfig.block_length)
    conf_thr = args.confidence_threshold if (args.confidence_threshold is not None and args.confidence_threshold > 0) else None

    cfg = CMPOConfig(
        model_name=args.model,
        block_diffusion=args.block_diffusion or is_sdar,
        enable_thinking=args.enable_thinking or is_sdar,
        shift_logits=args.shift_logits,
        use_lora=args.lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        gradient_checkpointing=args.grad_ckpt,
        gen_length=args.gen_length,
        diffusion_steps=args.diffusion_steps,
        block_length=block_length,
        train_temperature=args.train_temperature,
        eval_temperature=args.eval_temperature,
        use_prefix_cache=args.prefix_cache,
        confidence_threshold=conf_thr,
        group_size=args.group_size,
        loss_mode=args.loss_mode,
        tau=args.tau,
        beta=args.beta,
        uncertainty_prob=args.uncertainty_prob,
        min_mask_frac=args.min_mask_frac,
        max_mask_frac=args.max_mask_frac,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        prompts_per_step=args.prompts_per_step,
        total_steps=args.steps,
        save_every=args.save_every,
        keep_local_checkpoints=args.keep_local_checkpoints,
        eval_every=args.eval_every,
        eval_samples=eval_samples,
        eval_batch_size=args.eval_batch_size,
        eval_preview_count=args.eval_preview_count,
        output_dir=output_dir,
        seed=args.seed,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=run_name,
        hf_repo_id=args.hf_repo_id,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.float32

    print(
        f"Loading {cfg.model_name} on {device} ({dtype}) | CMPO ({cfg.loss_mode}) | LoRA={cfg.use_lora} | "
        f"block_diffusion={cfg.block_diffusion} | block_length={cfg.block_length} | "
        f"G={cfg.group_size} | tau={cfg.tau} | beta={cfg.beta} | lr={cfg.lr}"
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
        merge_adapter_path=args.init_adapter,
    )

    dataset = load_task(
        args.task,
        split="train",
        num_samples=args.num_train_samples,
        seed=args.seed,
        data_path=args.data_path,
    )
    print(f"Loaded {len(dataset)} training samples for task '{args.task}'.")

    with open(os.path.join(cfg.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)

    val_dataset = None
    if args.eval:
        val_dataset = load_task(
            args.task,
            split="test",
            num_samples=eval_samples,
            seed=args.seed,
            data_path=args.data_path,
        )
        when = f"every {cfg.eval_every} steps" if cfg.eval_every > 0 else "at the end"
        print(f"Loaded {len(val_dataset)} validation samples for task '{args.task}' (base eval + {when}).")

    trainer = CMPOTrainer(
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
