"""Clean, self-contained ESPO trainer in pure PyTorch."""

import copy
import dataclasses
import json
import os
import random
import time
from typing import Optional

import torch
from tqdm import tqdm

from .config import ESPOConfig
from .diffusion import estimate_elbo, generate, get_stop_token_ids
from .loss import espo_loss
from .tasks import TaskSample, score_completion


def _load_dotenv(env_path: str = ".env") -> None:
    if not os.path.isfile(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


class ESPOTrainer:
    """ELBO-based Sequence-level Policy Optimization trainer for Masked Diffusion LMs."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        mask_token_id: int,
        task_name: str,
        config: ESPOConfig,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.mask_token_id = mask_token_id
        self.task_name = task_name
        self.cfg = config
        self.device = next(model.parameters()).device
        self.stop_token_ids = get_stop_token_ids(tokenizer)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable parameters found in model.")

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=config.lr,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )
        base_dtype = next(model.parameters()).dtype
        self.use_fp16_scaler = (
            self.device.type == "cuda"
            and base_dtype == torch.float16
            and all(p.dtype == torch.float32 for p in trainable_params)
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16_scaler)

        # If LoRA is enabled, disable_adapter() gives the exact reference model at zero VRAM cost.
        if config.beta > 0.0 and not config.use_lora:
            self.ref_model: Optional[torch.nn.Module] = copy.deepcopy(model).eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)
        else:
            self.ref_model = None

    def _format_prompts(self, samples: list[TaskSample]) -> tuple[torch.Tensor, torch.Tensor]:
        texts: list[str] = []
        for sample in samples:
            try:
                text = self.tokenizer.apply_chat_template(
                    sample.prompt,
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=self.cfg.enable_thinking,
                )
            except TypeError:
                text = self.tokenizer.apply_chat_template(
                    sample.prompt,
                    add_generation_prompt=True,
                    tokenize=False,
                )
            texts.append(text)

        tok_kwargs = {}
        if self.cfg.block_diffusion:
            # Align the prompt end to the block grid so every generated block is a full block,
            # matching how SDAR-style models were trained (block-causal on absolute positions).
            tok_kwargs["pad_to_multiple_of"] = self.cfg.block_length
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
            **tok_kwargs,
        )
        return encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device)

    @torch.no_grad()
    def _compute_ref_elbo(
        self,
        seq: torch.Tensor,
        prompt_len: int,
        seeds: list[int],
        attn_mask: torch.Tensor,
        row_offset: int,
        total_batch: int,
    ) -> torch.Tensor:
        if self.cfg.use_lora:
            with self.model.disable_adapter():
                return estimate_elbo(
                    self.model,
                    seq,
                    prompt_len,
                    self.mask_token_id,
                    seeds=seeds,
                    coupled=self.cfg.coupled_sampling,
                    shift_logits=self.cfg.shift_logits,
                    attention_mask=attn_mask,
                    row_offset=row_offset,
                    total_batch=total_batch,
                    block_diffusion=self.cfg.block_diffusion,
                    block_length=self.cfg.block_length,
                )
        assert self.ref_model is not None
        return estimate_elbo(
            self.ref_model,
            seq,
            prompt_len,
            self.mask_token_id,
            seeds=seeds,
            coupled=self.cfg.coupled_sampling,
            shift_logits=self.cfg.shift_logits,
            attention_mask=attn_mask,
            row_offset=row_offset,
            total_batch=total_batch,
            block_diffusion=self.cfg.block_diffusion,
            block_length=self.cfg.block_length,
        )

    def _save_checkpoint(self, step: int) -> str:
        ckpt_dir = os.path.join(self.cfg.output_dir, f"step_{step}")
        os.makedirs(ckpt_dir, exist_ok=True)
        self.model.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)
        return ckpt_dir

    @torch.no_grad()
    def _run_validation(
        self,
        step: int,
        val_samples: list[TaskSample],
        wandb_run=None,
        base_metrics: Optional[dict[str, float]] = None,
        save_json_path: Optional[str] = None,
        eval_history_path: Optional[str] = None,
    ) -> dict[str, float]:
        self.model.eval()
        val_start = time.time()
        eval_bs = min(self.cfg.eval_batch_size, len(val_samples))
        sorted_indices = sorted(
            range(len(val_samples)),
            key=lambda i: len(val_samples[i].prompt[0]["content"]),
        )
        all_decoded: list[str] = [""] * len(val_samples)
        for start in tqdm(
            range(0, len(sorted_indices), eval_bs),
            desc=f"Val (step {step}, n={len(val_samples)})",
            leave=False,
        ):
            idx_chunk = sorted_indices[start : start + eval_bs]
            batch = [val_samples[i] for i in idx_chunk]
            prompt_ids, prompt_mask = self._format_prompts(batch)
            prompt_len = prompt_ids.shape[1]
            out = generate(
                model=self.model,
                prompt_ids=prompt_ids,
                attention_mask=prompt_mask,
                mask_id=self.mask_token_id,
                gen_length=self.cfg.gen_length,
                steps=self.cfg.diffusion_steps,
                block_length=self.cfg.block_length,
                temperature=self.cfg.eval_temperature,
                remasking=self.cfg.remasking,
                shift_logits=self.cfg.shift_logits,
                use_prefix_cache=self.cfg.use_prefix_cache,
                confidence_threshold=self.cfg.confidence_threshold,
                block_diffusion=self.cfg.block_diffusion,
                eos_token_id=self.stop_token_ids,
            )
            decoded_chunk = self.tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
            for orig_idx, text in zip(idx_chunk, decoded_chunk):
                all_decoded[orig_idx] = text

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        total_rew = 0.0
        total_acc = 0
        lines = []
        for idx, (text, sample) in enumerate(zip(all_decoded, val_samples)):
            rew, ok = score_completion(self.task_name, text, sample.metadata)
            total_rew += rew
            total_acc += int(ok)
            if idx < self.cfg.eval_preview_count:
                preview = text.replace("\n", "\\n")[:220]
                lines.append(
                    f"  [Sample {idx}] score={rew:.3f} ok={ok} | meta={sample.metadata} | out={preview!r}"
                )

        n = len(val_samples)
        val_metrics: dict[str, float] = {
            "val_reward": total_rew / float(n),
            "val_accuracy": total_acc / float(n),
        }
        if base_metrics is not None:
            val_metrics["val_accuracy_delta"] = val_metrics["val_accuracy"] - base_metrics["val_accuracy"]
            val_metrics["val_reward_delta"] = val_metrics["val_reward"] - base_metrics["val_reward"]

        elapsed_s = round(time.time() - val_start, 2)
        tag = "Base Eval @ step 0" if step == 0 else f"Val @ step {step}"
        delta_str = ""
        if base_metrics is not None:
            delta_str = (
                f" (delta acc={val_metrics['val_accuracy_delta']:+.3f}, "
                f"rew={val_metrics['val_reward_delta']:+.3f})"
            )
        tqdm.write(
            f"[{tag} | n={n} | {elapsed_s:.1f}s] acc={val_metrics['val_accuracy']:.3f} | "
            f"reward={val_metrics['val_reward']:.3f}{delta_str}"
        )
        for line in lines:
            tqdm.write(line)

        record = {
            "step": step,
            "num_samples": n,
            "elapsed_s": elapsed_s,
            **val_metrics,
        }
        if save_json_path is not None:
            with open(save_json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "model": self.cfg.model_name,
                        "task": self.task_name,
                        "gen_length": self.cfg.gen_length,
                        "diffusion_steps": self.cfg.diffusion_steps,
                        **record,
                    },
                    f,
                    indent=2,
                )
        if eval_history_path is not None:
            with open(eval_history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        if wandb_run is not None:
            wandb_run.log(val_metrics, step=step)
        return val_metrics

    def train(
        self,
        dataset: list[TaskSample],
        val_dataset: Optional[list[TaskSample]] = None,
    ) -> None:
        if not dataset:
            raise ValueError("Training dataset is empty.")

        os.makedirs(self.cfg.output_dir, exist_ok=True)
        metrics_path = os.path.join(self.cfg.output_dir, "metrics.jsonl")
        eval_history_path = os.path.join(self.cfg.output_dir, "eval_history.jsonl")
        base_eval_path = os.path.join(self.cfg.output_dir, "base_eval.json")
        rng = random.Random(self.cfg.seed)

        wandb_run = None
        if self.cfg.use_wandb:
            _load_dotenv()
            import wandb

            wandb_run = wandb.init(
                project=self.cfg.wandb_project,
                name=self.cfg.wandb_run_name or os.path.basename(os.path.abspath(self.cfg.output_dir)),
                config=dataclasses.asdict(self.cfg),
            )

        num_prompts = self.cfg.prompts_per_step
        group_size = self.cfg.group_size
        total_rollouts = num_prompts * group_size
        gen_bs = min(self.cfg.gen_batch_size, total_rollouts)
        micro_bs = min(self.cfg.micro_batch_size, total_rollouts)

        try:
            base_metrics: Optional[dict[str, float]] = None
            if val_dataset:
                base_metrics = self._run_validation(
                    step=0,
                    val_samples=val_dataset,
                    wandb_run=wandb_run,
                    save_json_path=base_eval_path,
                    eval_history_path=eval_history_path,
                )

            pbar = tqdm(range(1, self.cfg.total_steps + 1), desc=f"ESPO ({self.task_name})")
            for step in pbar:
                step_start = time.time()
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)
                prompt_samples = [rng.choice(dataset) for _ in range(num_prompts)]
                repeated_samples = [s for s in prompt_samples for _ in range(group_size)]

                prompt_ids, prompt_mask = self._format_prompts(repeated_samples)
                prompt_len = prompt_ids.shape[1]

                # 1. Rollout generation under current policy (Fast-dLLM v1 + gen_bs)
                self.model.eval()
                seqs_list: list[torch.Tensor] = []
                for start in range(0, total_rollouts, gen_bs):
                    end = min(start + gen_bs, total_rollouts)
                    out = generate(
                        model=self.model,
                        prompt_ids=prompt_ids[start:end],
                        attention_mask=prompt_mask[start:end],
                        mask_id=self.mask_token_id,
                        gen_length=self.cfg.gen_length,
                        steps=self.cfg.diffusion_steps,
                        block_length=self.cfg.block_length,
                        temperature=self.cfg.train_temperature,
                        remasking=self.cfg.remasking,
                        shift_logits=self.cfg.shift_logits,
                        use_prefix_cache=self.cfg.use_prefix_cache,
                        confidence_threshold=self.cfg.confidence_threshold,
                        block_diffusion=self.cfg.block_diffusion,
                        eos_token_id=self.stop_token_ids,
                    )
                    seqs_list.append(out)
                full_seqs = torch.cat(seqs_list, dim=0)  # [N, prompt_len + gen_length]
                full_attn = torch.nn.functional.pad(prompt_mask, (0, self.cfg.gen_length), value=1)
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

                # 2. Verifiable reward scoring & group-relative advantage (Eq. 4)
                completion_ids = full_seqs[:, prompt_len:]
                decoded = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)

                rewards_list: list[float] = []
                correct_count = 0
                for text, sample in zip(decoded, repeated_samples):
                    rew, is_correct = score_completion(self.task_name, text, sample.metadata)
                    rewards_list.append(rew)
                    correct_count += int(is_correct)

                rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32)
                grouped = rewards.view(num_prompts, group_size)
                advantages = (grouped - grouped.mean(dim=1, keepdim=True)).reshape(-1)

                # 3. Pre-sample MC mask seeds (num_iterations x num_mc) for antithetic sharing
                agg_metrics = {"loss": 0.0, "policy_loss": 0.0, "kl": 0.0, "clip_frac": 0.0}
                grad_norm_val = 0.0

                skip_update = float(advantages.abs().max().item()) < 1e-8 and self.cfg.beta == 0.0
                if not skip_update:
                    iter_seeds = [
                        [rng.randint(0, 2**31 - 1) for _ in range(self.cfg.num_mc)]
                        for _ in range(self.cfg.num_iterations)
                    ]

                    # 4. Precompute old-policy (itr >= 1) & reference-policy ELBOs (no grad)
                    # Note: on itr_idx == 0, theta == theta_old so old_elbo == elbo_theta.detach().
                    old_elbos_per_iter: list[Optional[torch.Tensor]] = []
                    ref_elbos_per_iter: list[Optional[torch.Tensor]] = []
                    need_old_precompute = self.cfg.num_iterations > 1
                    need_ref_precompute = self.cfg.beta > 0.0
                    if need_old_precompute or need_ref_precompute:
                        with torch.no_grad():
                            for itr_idx, seeds in enumerate(iter_seeds):
                                old_chunks = []
                                ref_chunks = []
                                compute_old = itr_idx > 0
                                if compute_old or need_ref_precompute:
                                    for start in range(0, total_rollouts, gen_bs):
                                        end = min(start + gen_bs, total_rollouts)
                                        if compute_old:
                                            old_chunks.append(
                                                estimate_elbo(
                                                    self.model,
                                                    full_seqs[start:end],
                                                    prompt_len,
                                                    self.mask_token_id,
                                                    seeds=seeds,
                                                    coupled=self.cfg.coupled_sampling,
                                                    shift_logits=self.cfg.shift_logits,
                                                    attention_mask=full_attn[start:end],
                                                    row_offset=start,
                                                    total_batch=total_rollouts,
                                                    block_diffusion=self.cfg.block_diffusion,
                                                    block_length=self.cfg.block_length,
                                                )
                                            )
                                        if need_ref_precompute:
                                            ref_chunks.append(
                                                self._compute_ref_elbo(
                                                    full_seqs[start:end],
                                                    prompt_len,
                                                    seeds=seeds,
                                                    attn_mask=full_attn[start:end],
                                                    row_offset=start,
                                                    total_batch=total_rollouts,
                                                )
                                            )
                                old_elbos_per_iter.append(torch.cat(old_chunks, dim=0) if compute_old else None)
                                ref_elbos_per_iter.append(torch.cat(ref_chunks, dim=0) if need_ref_precompute else None)
                    else:
                        old_elbos_per_iter = [None] * self.cfg.num_iterations
                        ref_elbos_per_iter = [None] * self.cfg.num_iterations

                    # 5. Policy update iterations (mu steps reusing rollouts)
                    self.model.train()
                    for itr_idx in range(self.cfg.num_iterations):
                        seeds = iter_seeds[itr_idx]
                        old_elbos = old_elbos_per_iter[itr_idx]
                        ref_elbos = ref_elbos_per_iter[itr_idx]

                        self.optimizer.zero_grad(set_to_none=True)
                        for start in range(0, total_rollouts, micro_bs):
                            end = min(start + micro_bs, total_rollouts)
                            elbo_theta = estimate_elbo(
                                self.model,
                                full_seqs[start:end],
                                prompt_len,
                                self.mask_token_id,
                                seeds=seeds,
                                coupled=self.cfg.coupled_sampling,
                                shift_logits=self.cfg.shift_logits,
                                attention_mask=full_attn[start:end],
                                row_offset=start,
                                total_batch=total_rollouts,
                                block_diffusion=self.cfg.block_diffusion,
                                block_length=self.cfg.block_length,
                            )
                            loss, m = espo_loss(
                                elbo_theta=elbo_theta,
                                elbo_old=old_elbos[start:end] if old_elbos is not None else elbo_theta.detach(),
                                advantages=advantages[start:end],
                                seq_len=self.cfg.gen_length,
                                clip_eps=self.cfg.clip_eps,
                                elbo_ref=ref_elbos[start:end] if ref_elbos is not None else None,
                                beta=self.cfg.beta,
                                kl_estimator=self.cfg.kl_estimator,
                            )
                            weight = (end - start) / float(total_rollouts)
                            self.scaler.scale(loss * weight).backward()
                            for k in agg_metrics:
                                agg_metrics[k] += m[k] * (weight / float(self.cfg.num_iterations))

                        self.scaler.unscale_(self.optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            [p for p in self.model.parameters() if p.requires_grad],
                            self.cfg.max_grad_norm,
                        )
                        grad_norm_val = float(grad_norm)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()

                elapsed = time.time() - step_start
                peak_vram_gb = (
                    round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 2)
                    if self.device.type == "cuda"
                    else 0.0
                )
                record = {
                    "step": step,
                    "reward": float(rewards.mean().item()),
                    "reward_std": float(rewards.std(unbiased=False).item()),
                    "accuracy": correct_count / float(total_rollouts),
                    "loss": agg_metrics["loss"],
                    "policy_loss": agg_metrics["policy_loss"],
                    "kl": agg_metrics["kl"],
                    "clip_frac": agg_metrics["clip_frac"],
                    "grad_norm": grad_norm_val,
                    "peak_vram_gb": peak_vram_gb,
                    "elapsed_s": round(elapsed, 2),
                }
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")

                if wandb_run is not None:
                    wandb_run.log({k: v for k, v in record.items() if k != "step"}, step=step)

                if val_dataset and self.cfg.eval_every > 0 and step % self.cfg.eval_every == 0:
                    self._run_validation(
                        step,
                        val_dataset,
                        wandb_run=wandb_run,
                        base_metrics=base_metrics,
                        eval_history_path=eval_history_path,
                    )

                pbar.set_postfix(
                    rew=f"{record['reward']:.3f}",
                    acc=f"{record['accuracy']:.3f}",
                    kl=f"{record['kl']:.4f}",
                    vram=f"{peak_vram_gb:.1f}G",
                    t=f"{elapsed:.1f}s",
                )

                if self.cfg.save_every > 0 and step % self.cfg.save_every == 0:
                    self._save_checkpoint(step)

            if val_dataset and (self.cfg.eval_every <= 0 or self.cfg.total_steps % self.cfg.eval_every != 0):
                self._run_validation(
                    self.cfg.total_steps,
                    val_dataset,
                    wandb_run=wandb_run,
                    base_metrics=base_metrics,
                    eval_history_path=eval_history_path,
                )

            self._save_checkpoint(self.cfg.total_steps)
        finally:
            if wandb_run is not None:
                wandb_run.finish()
