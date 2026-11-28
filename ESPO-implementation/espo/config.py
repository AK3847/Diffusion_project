"""Configuration dataclass for ESPO training and evaluation."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ESPOConfig:
    """Hyperparameters for ESPO tuned by default for 16 GB VRAM (RTX 5060 Ti)."""

    # Model
    model_name: str = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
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
    gradient_checkpointing: bool = False
    enable_thinking: bool = False

    # Diffusion generation
    gen_length: int = 128
    diffusion_steps: int = 64
    block_length: int = 32
    train_temperature: float = 0.9
    eval_temperature: float = 0.0
    remasking: str = "low_confidence"
    use_prefix_cache: bool = True
    confidence_threshold: Optional[float] = 0.9

    # Logging & Checkpoints
    use_wandb: bool = False
    wandb_project: str = "espo"
    wandb_run_name: Optional[str] = None
    hf_repo_id: Optional[str] = None

    # ESPO RL objective
    group_size: int = 6
    num_iterations: int = 2  # mu: policy updates per rollout batch
    num_mc: int = 1  # M: Monte Carlo samples (coupled=True covers 100% of tokens)
    coupled_sampling: bool = True
    # L2: reuse the same ELBO masks across the mu updates of a rollout batch, so old-policy and
    # reference ELBOs are computed once per batch instead of once per update (approximation).
    share_masks: bool = False
    # Middle ground: refresh masks every N updates (overrides share_masks when > 0; 1 = paper).
    mask_refresh_every: int = 0
    clip_eps: float = 0.2
    beta: float = 0.01
    kl_estimator: str = "k2"

    # Optimization
    lr: float = 2e-5
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.99)
    max_grad_norm: float = 0.2
    prompts_per_step: int = 2
    gen_batch_size: int = 12
    micro_batch_size: int = 4
    total_steps: int = 200
    save_every: int = 50
    keep_local_checkpoints: int = 2  # Retain only N most recent local step_* dirs (0 = keep all)
    eval_every: int = 50
    eval_samples: Optional[int] = None  # None = full test split
    eval_batch_size: int = 32
    eval_preview_count: int = 2
    seed: int = 42
    output_dir: str = "runs/espo"
