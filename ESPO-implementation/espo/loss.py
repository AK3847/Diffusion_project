"""ESPO loss and KL-divergence estimators (Sections 4.1 & 4.2, Appendix C.2)."""

from typing import Optional

import torch


def compute_kl(
    elbo_theta: torch.Tensor,
    elbo_ref: torch.Tensor,
    estimator: str = "k2",
) -> torch.Tensor:
    """Estimate sequence-level KL(pi_theta || pi_ref) from ELBO proxies.

    Args:
        elbo_theta: Sequence ELBO under current policy, shape [B].
        elbo_ref: Sequence ELBO under reference policy, shape [B].
        estimator: One of 'k2' (default, Eq. 10/30), 'k3' (Eq. 9), or 'k1' (Eq. 28).
    """
    if estimator == "k2":
        return 0.5 * (elbo_theta - elbo_ref) ** 2
    if estimator == "k3":
        diff = elbo_ref - elbo_theta
        return torch.exp(diff) - 1.0 - diff
    if estimator == "k1":
        return elbo_theta - elbo_ref
    raise ValueError(f"Unknown KL estimator '{estimator}'. Expected 'k1', 'k2', or 'k3'.")


def espo_loss(
    elbo_theta: torch.Tensor,
    elbo_old: torch.Tensor,
    advantages: torch.Tensor,
    seq_len: int,
    clip_eps: float = 0.2,
    elbo_ref: Optional[torch.Tensor] = None,
    beta: float = 0.01,
    kl_estimator: str = "k2",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the stabilized ESPO objective (Eq. 7, Eq. 8, Eq. 10).

    Uses per-token length normalization inside the exponent for the sequence-level
    importance ratio and normalizes the KL penalty by seq_len.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")

    # Length-normalized sequence importance ratio: exp((L_theta - L_old) / L)
    log_ratio = (elbo_theta - elbo_old) / float(seq_len)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    surr1 = ratio * advantages
    surr2 = clipped_ratio * advantages
    policy_loss = -torch.minimum(surr1, surr2).mean()

    if beta > 0.0 and elbo_ref is not None:
        kl_per_token = compute_kl(elbo_theta, elbo_ref, estimator=kl_estimator).mean() / float(seq_len)
        total_loss = policy_loss + beta * kl_per_token
    else:
        kl_per_token = elbo_theta.new_zeros(())
        total_loss = policy_loss

    with torch.no_grad():
        is_low_clipped = (ratio < 1.0 - clip_eps) & (advantages < 0.0)
        is_high_clipped = (ratio > 1.0 + clip_eps) & (advantages > 0.0)
        clip_frac = (is_low_clipped | is_high_clipped).float().mean().item()
        metrics = {
            "loss": total_loss.item(),
            "policy_loss": policy_loss.item(),
            "kl": kl_per_token.item(),
            "clip_frac": clip_frac,
            "mean_ratio": ratio.mean().item(),
        }

    return total_loss, metrics
