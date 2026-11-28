"""CLI entrypoint for ESPO fine-tuning on a Masked Diffusion LM.

Hyperparameters come from (lowest to highest priority):
  1. built-in defaults below,
  2. a YAML file passed with --config (keys = the flag names with '_' instead of '-'),
  3. explicit command-line flags.

  python train.py --config configs/countdown_sdar.yaml
  python train.py --config configs/countdown_sdar.yaml --steps 10 --eval-every 0   # quick test
"""

import argparse
import dataclasses
import json
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

from espo import ESPOConfig, ESPOTrainer, load_mdlm
from espo.tasks import load_task

BOOL = argparse.BooleanOptionalAction  # gives --flag / --no-flag


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a Masked Diffusion LM with ESPO.")
    p.add_argument("--config", type=str, default=None, help="YAML file with hyperparameters (CLI flags override it).")

    # Task & model
    p.add_argument("--task", type=str, default="sudoku", choices=["sudoku", "countdown", "gsm8k"])
    p.add_argument("--model", type=str, default=ESPOConfig.model_name)
    p.add_argument("--block-diffusion", action=BOOL, default=False, help="Block-diffusion generation & ELBO (auto-on for SDAR models).")
    p.add_argument("--enable-thinking", action=BOOL, default=False, help="Chat-template thinking mode (auto-on for SDAR models).")
    p.add_argument("--shift-logits", action=BOOL, default=False, help="Dream-style shifted logits.")
    p.add_argument("--data-path", type=str, default=None, help="Optional local test-set path (sudoku CSV / countdown jsonl).")
    p.add_argument("--num-train-samples", type=int, default=None, help="Cap on training prompts (default: 2000 for sudoku, full dataset otherwise).")

    # Generation
    p.add_argument("--gen-length", type=int, default=ESPOConfig.gen_length)
    p.add_argument("--diffusion-steps", type=int, default=ESPOConfig.diffusion_steps)
    p.add_argument("--block-length", type=int, default=None, help="Default: 4 for SDAR models (their training block size), else 32.")
    p.add_argument("--prefix-cache", action=BOOL, default=ESPOConfig.use_prefix_cache, help="Fast-dLLM v1 PrefixCache (MDLM path).")
    p.add_argument("--confidence-threshold", type=float, default=ESPOConfig.confidence_threshold, help="Parallel-decoding threshold (<=0 or null to disable).")
    p.add_argument("--train-temperature", type=float, default=ESPOConfig.train_temperature)
    p.add_argument("--eval-temperature", type=float, default=ESPOConfig.eval_temperature)

    # ESPO objective
    p.add_argument("--group-size", type=int, default=ESPOConfig.group_size)
    p.add_argument("--num-iterations", type=int, default=ESPOConfig.num_iterations, help="mu: policy updates per rollout batch.")
    p.add_argument("--num-mc", type=int, default=ESPOConfig.num_mc, help="M: Monte Carlo mask samples per ELBO.")
    p.add_argument("--coupled", action=BOOL, default=ESPOConfig.coupled_sampling, help="Coupled complementary masking.")
    p.add_argument("--share-masks", action=BOOL, default=ESPOConfig.share_masks, help="L2: same ELBO masks for all mu updates of a batch (old/ref ELBOs computed once).")
    p.add_argument("--mask-refresh-every", type=int, default=ESPOConfig.mask_refresh_every, help="Refresh masks every N updates (>0 overrides --share-masks; 1 = fresh every update).")
    p.add_argument("--kl-estimator", type=str, default=ESPOConfig.kl_estimator, choices=["k1", "k2", "k3"])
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
    p.add_argument("--lora", action=BOOL, default=ESPOConfig.use_lora, help="LoRA (--no-lora = full fine-tuning).")
    p.add_argument("--lora-r", type=int, default=ESPOConfig.lora_r)
    p.add_argument("--lora-alpha", type=int, default=ESPOConfig.lora_alpha)
    p.add_argument("--grad-ckpt", action=BOOL, default=True, help="Gradient checkpointing.")
    p.add_argument("--seed", type=int, default=ESPOConfig.seed)

    # Evaluation, checkpoints, logging
    p.add_argument("--eval", action=BOOL, default=True, help="Base eval at step 0 + periodic/final validation.")
    p.add_argument("--eval-every", type=int, default=ESPOConfig.eval_every, help="Validate every N steps (0 = base and final only).")
    p.add_argument("--eval-samples", type=int, default=None, help="Validation sample cap (default: full test split).")
    p.add_argument("--eval-batch-size", type=int, default=ESPOConfig.eval_batch_size)
    p.add_argument("--eval-preview-count", type=int, default=ESPOConfig.eval_preview_count)
    p.add_argument("--save-every", type=int, default=ESPOConfig.save_every, help="Save LoRA adapter every N steps (0 = final only).")
    p.add_argument("--keep-local-checkpoints", type=int, default=ESPOConfig.keep_local_checkpoints, help="Max local step_* checkpoints to retain (0 = keep all).")
    p.add_argument("--init-adapter", type=str, default=None, help="Optional LoRA adapter to merge into base weights before attaching fresh ESPO LoRA.")
    p.add_argument("--run-name", type=str, default=None, help="Default: <config name or task>_<timestamp>.")
    p.add_argument("--output-dir", type=str, default=None, help="Default: runs/<run-name>.")
    p.add_argument("--wandb", action=BOOL, default=False, help="Weights & Biases logging (WANDB_API_KEY from env or .env).")
    p.add_argument("--wandb-project", type=str, default=ESPOConfig.wandb_project)
    p.add_argument("--wandb-entity", type=str, default=None, help="W&B team/user (optional).")
    p.add_argument("--hf-repo-id", type=str, default=None, help="Optional HF Hub repo ID (e.g. user/repo) to upload checkpoints and logs.")
    return p


def parse_args() -> argparse.Namespace:
    parser = build_parser()
    pre, _ = parser.parse_known_args()
    if pre.config:
        with open(pre.config, "r", encoding="utf-8") as f:
            file_cfg = yaml.safe_load(f) or {}
        if not isinstance(file_cfg, dict):
            parser.error(f"{pre.config} must contain a YAML mapping of hyperparameters.")
        actions = {a.dest: a for a in parser._actions}
        normalized = {str(k).replace("-", "_"): v for k, v in file_cfg.items()}
        unknown = sorted(k for k in normalized if k not in actions or k in ("help", "config"))
        if unknown:
            parser.error(f"Unknown key(s) in {pre.config}: {', '.join(unknown)}")
        for key, val in normalized.items():
            act = actions[key]
            # PyYAML reads e.g. `3e-6` as a string, so apply the flag's type to file values too.
            if val is not None and act.type is not None and not isinstance(val, bool):
                try:
                    normalized[key] = act.type(val)
                except (TypeError, ValueError):
                    parser.error(f"{pre.config}: bad value for '{key}': {val!r}")
            if act.choices is not None and normalized[key] not in act.choices:
                parser.error(f"{pre.config}: '{key}' must be one of {list(act.choices)}, got {val!r}")
            if isinstance(act, BOOL) and not isinstance(val, bool):
                parser.error(f"{pre.config}: '{key}' must be true/false, got {val!r}")
        parser.set_defaults(**normalized)
    return parser.parse_args()


class _Tee:
    """Mirror a stream to a log file (keeps tqdm/print output in runs/<run>/train.log)."""

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)
        return len(data)

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return self.stream.isatty()

    def fileno(self):
        return self.stream.fileno()


def main() -> None:
    args = parse_args()

    run_name = args.run_name
    if not run_name:
        base = os.path.splitext(os.path.basename(args.config))[0] if args.config else args.task
        run_name = f"{base}_{time.strftime('%Y%m%d_%H%M%S')}"
    output_dir = args.output_dir or os.path.join("runs", run_name)
    os.makedirs(output_dir, exist_ok=True)

    log_file = open(os.path.join(output_dir, "train.log"), "a", encoding="utf-8", buffering=1)
    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)

    # Save exactly what this run used (config file + CLI overrides merged).
    resolved = {k: v for k, v in vars(args).items() if k != "config"}
    resolved.update(run_name=run_name, output_dir=output_dir, config_file=args.config)
    with open(os.path.join(output_dir, "resolved_args.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)
    print(f"Run '{run_name}' -> {output_dir}" + (f" (config: {args.config})" if args.config else ""))

    if args.wandb_entity:
        os.environ.setdefault("WANDB_ENTITY", args.wandb_entity)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    eval_samples = args.eval_samples if (args.eval_samples and args.eval_samples > 0) else None
    is_sdar = "sdar" in args.model.lower()
    block_length = args.block_length if args.block_length is not None else (4 if is_sdar else ESPOConfig.block_length)
    conf_thr = args.confidence_threshold if (args.confidence_threshold is not None and args.confidence_threshold > 0) else None
    cfg = ESPOConfig(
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
        num_iterations=args.num_iterations,
        num_mc=args.num_mc,
        coupled_sampling=args.coupled,
        share_masks=args.share_masks,
        mask_refresh_every=args.mask_refresh_every,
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
        f"Loading {cfg.model_name} on {device} ({dtype}) | LoRA={cfg.use_lora} | KL={cfg.kl_estimator} | "
        f"block_diffusion={cfg.block_diffusion} | block_length={cfg.block_length} | mu={cfg.num_iterations} | M={cfg.num_mc} | "
        f"share_masks={cfg.share_masks} | mask_refresh_every={cfg.mask_refresh_every}"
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
