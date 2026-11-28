"""Minimal PyTorch implementation of ESPO (arXiv:2512.03759)."""

from .cmpo import CMPOConfig, CMPOTrainer, cmpo_loss, select_counterfactual_mask
from .config import ESPOConfig
from .diffusion import (
    estimate_elbo,
    forward_process,
    forward_shared_masked_logits,
    generate,
    generate_counterfactual_branches,
    load_mdlm,
)
from .loss import compute_kl, espo_loss
from .trainer import ESPOTrainer

__all__ = [
    "CMPOConfig",
    "CMPOTrainer",
    "ESPOConfig",
    "ESPOTrainer",
    "cmpo_loss",
    "compute_kl",
    "espo_loss",
    "estimate_elbo",
    "forward_process",
    "forward_shared_masked_logits",
    "generate",
    "generate_counterfactual_branches",
    "load_mdlm",
    "select_counterfactual_mask",
]
