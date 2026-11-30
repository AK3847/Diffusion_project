"""Counterfactual Mask-Branching Policy Optimization (CMPO) for Masked Diffusion LMs."""

from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
import random
import time
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .diffusion import (
    forward_shared_masked_logits,
    generate,
    generate_counterfactual_branches,
)
from .tasks import TaskSample, score_completion
from .trainer import ESPOTrainer, _load_dotenv


@dataclass
class CMPOConfig:
    """Hyperparameters for Counterfactual Mask-Branching Policy Optimization (CMPO)."""

    # Model
    model_name: str = "JetLM/SDAR-1.7B-Chat-b32"
    block_diffusion: bool = False
    shift_logits: bool = False
    use_lora: bool = True
    lora_r: int = 64
    lora_alpha: int = 64
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    gradient_checkpointing: bool = True
    enable_thinking: bool = False

    # Diffusion generation
    gen_length: int = 128
    diffusion_steps: int = 64
    block_length: int = 32
    train_temperature: float = 0.8
    eval_temperature: float = 0.0
    remasking: str = "low_confidence"
    use_prefix_cache: bool = True
    confidence_threshold: Optional[float] = 0.9

    # CMPO objective
    group_size: int = 6
    loss_mode: str = "v3"
    tau: float = 0.5
    beta: float = 0.05
    uncertainty_prob: float = 0.7
    min_mask_frac: float = 0.15
    max_mask_frac: float = 0.65

    # Optimization & Logging
    lr: float = 3e-5
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.99)
    max_grad_norm: float = 1.0
    prompts_per_step: int = 4
    total_steps: int = 300
    save_every: int = 50
    keep_local_checkpoints: int = 2
    eval_every: int = 50
    eval_samples: Optional[int] = None
    eval_batch_size: int = 32
    eval_preview_count: int = 2
    seed: int = 42
    output_dir: str = "runs/cmpo"
    use_wandb: bool = False
    wandb_project: str = "espo"
    wandb_run_name: Optional[str] = None
    hf_repo_id: Optional[str] = None


def select_counterfactual_mask(
    base_seqs: torch.Tensor,
    token_conf: torch.Tensor,
    prompt_len: int,
    stop_ids: Sequence[int],
    block_diffusion: bool,
    block_length: int,
    uncertainty_prob: float,
    min_mask_frac: float,
    max_mask_frac: float,
    rng: random.Random,
) -> tuple[torch.Tensor, Optional[list[int]]]:
    """Select one shared counterfactual mask per prompt (uncertainty-guided or multi-scale random).

    For block diffusion, chooses one active block per prompt and masks uncertain (or random) tokens
    within that block so downstream blocks can regenerate consistently.
    Returns:
        branch_mask: BoolTensor [P, gen_length] where True indicates masked tokens.
        branch_blocks: list of P block indices when block_diffusion=True, else None.
    """
    bs, total_len = base_seqs.shape
    gen_length = total_len - prompt_len
    device = base_seqs.device
    branch_mask = torch.zeros((bs, gen_length), dtype=torch.bool, device=device)
    branch_blocks: Optional[list[int]] = [] if block_diffusion else None
    stop_set = set(int(s) for s in stop_ids)

    for p in range(bs):
        comp_tokens = base_seqs[p, prompt_len:].tolist()
        active_len = gen_length
        if stop_set:
            for idx, tok in enumerate(comp_tokens):
                if tok in stop_set:
                    active_len = idx + 1
                    break
        active_len = max(min(gen_length, 4), active_len)
        frac = rng.uniform(min_mask_frac, max_mask_frac)
        use_uncert = rng.random() < uncertainty_prob

        if block_diffusion:
            n_act_blk = max(1, (active_len + block_length - 1) // block_length)
            if use_uncert:
                blk_scores = []
                for b in range(n_act_blk):
                    s = b * block_length
                    e = min((b + 1) * block_length, active_len)
                    blk_scores.append(float(token_conf[p, s:e].mean().item()))
                b_idx = min(range(n_act_blk), key=lambda b: blk_scores[b])
            else:
                b_idx = rng.randrange(n_act_blk)

            s = b_idx * block_length
            e = min((b_idx + 1) * block_length, active_len)
            span = max(1, e - s)
            k = max(min(span, 2), min(span, int(round(frac * span))))
            if use_uncert:
                _, low_idx = torch.topk(-token_conf[p, s:e], k=k)
                branch_mask[p, s + low_idx] = True
            else:
                chosen = rng.sample(range(s, e), k)
                branch_mask[p, chosen] = True
            assert branch_blocks is not None
            branch_blocks.append(b_idx)
        else:
            k = max(min(active_len, 2), min(active_len, int(round(frac * active_len))))
            if use_uncert:
                _, low_idx = torch.topk(-token_conf[p, :active_len], k=k)
                branch_mask[p, low_idx] = True
            else:
                chosen = rng.sample(range(active_len), k)
                branch_mask[p, chosen] = True

    return branch_mask, branch_blocks


def cmpo_loss(
    logits_theta: Sequence[torch.Tensor],
    logits_ref: Optional[Sequence[torch.Tensor]],
    branches: torch.Tensor,
    mask_positions: Sequence[torch.Tensor],
    rewards: torch.Tensor,
    prompt_len: int,
    group_size: int,
    tau: float = 0.5,
    beta: float = 0.05,
    loss_mode: str = "v3",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute CMPO loss + exact analytical KL over the masked subset M.

    Supports:
        loss_mode="v3": Bounded signed counterfactual preference loss (default).
        loss_mode="v1": Original Gibbs softmax-weighted CE over all G branches.
    Expects `logits_theta[p]` of shape [M_p, V] computed in ONE backbone pass per prompt,
    `branches` of shape [P * G, total_len], and `rewards` of shape [P, G].
    """
    if loss_mode not in ("v3", "v1"):
        raise ValueError(f"Unsupported loss_mode={loss_mode!r}; expected 'v3' or 'v1'.")

    num_prompts = len(logits_theta)
    if num_prompts == 0:
        zero = branches.new_zeros((), dtype=torch.float32)
        return zero, {"loss": 0.0, "ce_loss": 0.0, "kl": 0.0, "margin": 0.0}

    grouped_branches = branches.view(num_prompts, group_size, -1)
    ce_terms: list[torch.Tensor] = []
    kl_terms: list[torch.Tensor] = []
    margin_terms: list[torch.Tensor] = []

    for p in range(num_prompts):
        pos_p = mask_positions[p]
        r_p = rewards[p].float()
        log_p_theta = F.log_softmax(logits_theta[p].float(), dim=-1)  # [M_p, V]
        targets_p = grouped_branches[p, :, prompt_len + pos_p]  # [G, M_p]
        lp_theta_tok = torch.gather(
            log_p_theta.unsqueeze(0).expand(group_size, -1, -1),
            dim=-1,
            index=targets_p.unsqueeze(-1),
        ).squeeze(-1)  # [G, M_p]
        branch_lp_theta = lp_theta_tok.mean(dim=1)  # [G]

        if loss_mode == "v1":
            std_p = r_p.std(unbiased=False)
            adv_p = (r_p - r_p.mean()) / (std_p + 1e-4)
            weights_p = torch.softmax(adv_p / float(tau), dim=0).detach()
            ce_p = -(weights_p * branch_lp_theta).sum()
            ce_terms.append(ce_p)
            margin_terms.append(ce_p.new_zeros(()))
            log_p_ref = F.log_softmax(logits_ref[p].float(), dim=-1) if logits_ref is not None else None
        else:
            max_r = r_p.max()
            # Mode-seeking single-winner selection (ties broken by highest current policy log-prob)
            is_winner = r_p >= (max_r - 1e-6)
            tie_scores = torch.where(is_winner, branch_lp_theta.detach(), branch_lp_theta.new_full((), float("-inf")))
            best_g = int(torch.argmax(tie_scores).item())

            loser_mask = (r_p < (max_r - 1e-6)) & (targets_p != targets_p[best_g].unsqueeze(0)).any(dim=1)
            if not loser_mask.any():
                continue

            if logits_ref is not None:
                log_p_ref = F.log_softmax(logits_ref[p].float(), dim=-1)
                lp_ref_tok = torch.gather(
                    log_p_ref.unsqueeze(0).expand(group_size, -1, -1),
                    dim=-1,
                    index=targets_p.unsqueeze(-1),
                ).squeeze(-1)
                delta = branch_lp_theta - lp_ref_tok.mean(dim=1).detach()
            else:
                log_p_ref = None
                delta = branch_lp_theta

            loser_idx = torch.nonzero(loser_mask, as_tuple=False).squeeze(-1)
            reward_gaps = (max_r - r_p[loser_idx]).detach()
            margins = delta[best_g] - delta[loser_idx]
            pref_p = (reward_gaps * F.softplus(-margins / float(tau))).mean()
            ce_terms.append(pref_p)
            margin_terms.append(margins.detach().mean())

        if beta > 0.0 and log_p_ref is not None:
            p_theta = log_p_theta.exp()
            kl_p = (p_theta * (log_p_theta - log_p_ref)).sum(dim=-1).mean()
            kl_terms.append(kl_p)

    if not ce_terms:
        zero = branches.new_zeros((), dtype=torch.float32)
        return zero, {"loss": 0.0, "ce_loss": 0.0, "kl": 0.0, "margin": 0.0}

    ce_loss = torch.stack(ce_terms).mean()
    margin_mean = float(torch.stack(margin_terms).mean().item())
    if kl_terms and beta > 0.0:
        kl_loss = torch.stack(kl_terms).mean()
        total_loss = ce_loss + float(beta) * kl_loss
    else:
        kl_loss = ce_loss.new_zeros(())
        total_loss = ce_loss

    metrics = {
        "loss": float(total_loss.item()),
        "ce_loss": float(ce_loss.item()),
        "kl": float(kl_loss.item()),
        "margin": margin_mean,
    }
    return total_loss, metrics


class CMPOTrainer(ESPOTrainer):
    """Counterfactual Mask-Branching Policy Optimization trainer (single-pass RL at SFT cost)."""

    @torch.no_grad()
    def _compute_ref_masked_logits(
        self,
        base_seqs: torch.Tensor,
        prompt_len: int,
        branch_mask: torch.Tensor,
        attn_mask: torch.Tensor,
        branch_blocks: Optional[Sequence[int]],
    ) -> list[torch.Tensor]:
        if self.cfg.use_lora:
            with self.model.disable_adapter():
                logits_ref, _ = forward_shared_masked_logits(
                    self.model,
                    base_seqs,
                    prompt_len,
                    self.mask_token_id,
                    branch_mask,
                    attention_mask=attn_mask,
                    shift_logits=self.cfg.shift_logits,
                    block_diffusion=self.cfg.block_diffusion,
                    block_length=self.cfg.block_length,
                    branch_blocks=branch_blocks,
                )
            return logits_ref

        assert self.ref_model is not None
        logits_ref, _ = forward_shared_masked_logits(
            self.ref_model,
            base_seqs,
            prompt_len,
            self.mask_token_id,
            branch_mask,
            attention_mask=attn_mask,
            shift_logits=self.cfg.shift_logits,
            block_diffusion=self.cfg.block_diffusion,
            block_length=self.cfg.block_length,
            branch_blocks=branch_blocks,
        )
        return logits_ref

    def train(
        self,
        dataset: list[TaskSample],
        val_dataset: Optional[list[TaskSample]] = None,
    ) -> None:
        if not dataset:
            raise ValueError("Training dataset is empty.")

        os.makedirs(self.cfg.output_dir, exist_ok=True)
        rng = random.Random(self.cfg.seed)
        torch.manual_seed(self.cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.cfg.seed)

        wandb_run = None
        if self.cfg.use_wandb:
            _load_dotenv()
            import wandb

            wandb_run = wandb.init(
                project=self.cfg.wandb_project,
                name=self.cfg.wandb_run_name,
                config=vars(self.cfg) if not hasattr(self.cfg, "__dataclass_fields__") else self.cfg.__dict__,
            )

        metrics_path = os.path.join(self.cfg.output_dir, "metrics.jsonl")
        eval_history_path = os.path.join(self.cfg.output_dir, "eval_history.jsonl")
        base_eval_path = os.path.join(self.cfg.output_dir, "base_eval.json")
        base_metrics: Optional[dict[str, float]] = None

        try:
            if val_dataset:
                base_metrics = self._run_validation(
                    0,
                    val_dataset,
                    wandb_run=wandb_run,
                    base_metrics=None,
                    save_json_path=base_eval_path,
                    eval_history_path=eval_history_path,
                )

            pbar = tqdm(range(1, self.cfg.total_steps + 1), desc=f"CMPO ({self.task_name})")
            num_prompts = self.cfg.prompts_per_step
            group_size = self.cfg.group_size

            for step in pbar:
                step_start = time.time()
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)

                prompt_samples = [rng.choice(dataset) for _ in range(num_prompts)]
                prompt_ids, prompt_mask = self._format_prompts(prompt_samples)
                prompt_len = prompt_ids.shape[1]

                # 1. Single base rollout per prompt (1x instead of Gx) + per-token confidence
                self.model.eval()
                base_seqs, token_conf = generate(
                    model=self.model,
                    prompt_ids=prompt_ids,
                    attention_mask=prompt_mask,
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
                    return_confidence=True,
                )
                self._sync()
                t_base_gen = time.time() - step_start

                # 2. Pick shared counterfactual mask per prompt & branch G counterfactuals
                t1 = time.time()
                branch_mask, branch_blocks = select_counterfactual_mask(
                    base_seqs=base_seqs,
                    token_conf=token_conf,
                    prompt_len=prompt_len,
                    stop_ids=self.stop_token_ids,
                    block_diffusion=self.cfg.block_diffusion,
                    block_length=self.cfg.block_length,
                    uncertainty_prob=self.cfg.uncertainty_prob,
                    min_mask_frac=self.cfg.min_mask_frac,
                    max_mask_frac=self.cfg.max_mask_frac,
                    rng=rng,
                )
                branches = generate_counterfactual_branches(
                    model=self.model,
                    base_seqs=base_seqs,
                    attention_mask=prompt_mask,
                    prompt_len=prompt_len,
                    mask_id=self.mask_token_id,
                    branch_mask=branch_mask,
                    group_size=group_size,
                    steps=self.cfg.diffusion_steps,
                    block_length=self.cfg.block_length,
                    temperature=self.cfg.train_temperature,
                    remasking=self.cfg.remasking,
                    shift_logits=self.cfg.shift_logits,
                    use_prefix_cache=self.cfg.use_prefix_cache,
                    confidence_threshold=self.cfg.confidence_threshold,
                    block_diffusion=self.cfg.block_diffusion,
                    eos_token_id=self.stop_token_ids,
                    branch_blocks=branch_blocks,
                )
                self._sync()
                t_branch_gen = time.time() - t1

                # 3. Verify all P * G branches
                repeated_samples = [s for s in prompt_samples for _ in range(group_size)]
                decoded = self.tokenizer.batch_decode(branches[:, prompt_len:], skip_special_tokens=True)
                rewards_list: list[float] = []
                correct_list: list[int] = []
                for text, sample in zip(decoded, repeated_samples):
                    rew, ok = score_completion(self.task_name, text, sample.metadata)
                    rewards_list.append(rew)
                    correct_list.append(int(ok))

                rewards = torch.tensor(rewards_list, device=self.device, dtype=torch.float32).view(num_prompts, group_size)
                correct_mat = torch.tensor(correct_list, device=self.device, dtype=torch.float32).view(num_prompts, group_size)
                active_mask = (rewards.max(dim=1).values - rewards.min(dim=1).values) > 1e-6
                active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1).tolist()

                # 4. Single shared-state forward + backward pass ONLY over active prompts
                t2 = time.time()
                loss_metrics = {"loss": 0.0, "ce_loss": 0.0, "kl": 0.0, "margin": 0.0}
                grad_norm_val = 0.0
                mean_masked = float(branch_mask.sum(dim=1).float().mean().item())

                if active_indices:
                    act_t = torch.tensor(active_indices, dtype=torch.long, device=self.device)
                    act_base = base_seqs[act_t]
                    act_attn = prompt_mask[act_t]
                    act_bmask = branch_mask[act_t]
                    act_bblocks = [branch_blocks[i] for i in active_indices] if branch_blocks is not None else None
                    act_branches = branches.view(num_prompts, group_size, -1)[act_t].reshape(-1, branches.shape[1])
                    act_rewards = rewards[act_t]

                    logits_ref = (
                        self._compute_ref_masked_logits(act_base, prompt_len, act_bmask, act_attn, act_bblocks)
                        if self.cfg.beta > 0.0
                        else None
                    )

                    self.model.train()
                    self.optimizer.zero_grad(set_to_none=True)
                    logits_theta, mask_positions = forward_shared_masked_logits(
                        self.model,
                        act_base,
                        prompt_len,
                        self.mask_token_id,
                        act_bmask,
                        attention_mask=act_attn,
                        shift_logits=self.cfg.shift_logits,
                        block_diffusion=self.cfg.block_diffusion,
                        block_length=self.cfg.block_length,
                        branch_blocks=act_bblocks,
                    )
                    loss, loss_metrics = cmpo_loss(
                        logits_theta=logits_theta,
                        logits_ref=logits_ref,
                        branches=act_branches,
                        mask_positions=mask_positions,
                        rewards=act_rewards,
                        prompt_len=prompt_len,
                        group_size=group_size,
                        tau=self.cfg.tau,
                        beta=self.cfg.beta,
                        loss_mode=self.cfg.loss_mode,
                    )
                    if loss.requires_grad:
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            [p for p in self.model.parameters() if p.requires_grad],
                            self.cfg.max_grad_norm,
                        )
                        grad_norm_val = float(grad_norm)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()

                self._sync()
                t_update = time.time() - t2
                elapsed = time.time() - step_start
                peak_vram_gb = (
                    round(torch.cuda.max_memory_allocated(self.device) / (1024**3), 2)
                    if self.device.type == "cuda"
                    else 0.0
                )

                record = {
                    "step": step,
                    "reward": float(rewards.mean().item()),
                    "best_reward": float(rewards.max(dim=1).values.mean().item()),
                    "accuracy": float(correct_mat.mean().item()),
                    "any_solve_rate": float((correct_mat.sum(dim=1) > 0).float().mean().item()),
                    "active_prompt_frac": len(active_indices) / float(num_prompts),
                    "mean_masked_tokens": round(mean_masked, 1),
                    "loss": loss_metrics["loss"],
                    "ce_loss": loss_metrics["ce_loss"],
                    "kl": loss_metrics["kl"],
                    "margin": loss_metrics["margin"],
                    "grad_norm": grad_norm_val,
                    "peak_vram_gb": peak_vram_gb,
                    "time_base_gen_s": round(t_base_gen, 2),
                    "time_branch_gen_s": round(t_branch_gen, 2),
                    "time_update_s": round(t_update, 2),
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
                    best=f"{record['best_reward']:.3f}",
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
