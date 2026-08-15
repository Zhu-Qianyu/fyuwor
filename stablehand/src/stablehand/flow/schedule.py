"""Per-channel quality-aware flow-matching schedule (Eq. 8)."""

from __future__ import annotations

import torch


def alpha_schedule(tau: torch.Tensor, q_tilde: torch.Tensor) -> torch.Tensor:
    """alpha(tau, q) = 1 - (1 - tau) * (1 - q).

    tau is broadcastable to q_tilde (scalar, (B,), or (B, 1, 1)).
    Extremes: q=0 -> alpha=tau (standard CFM); q=1 -> alpha=1 (frozen).
    """
    while tau.ndim < q_tilde.ndim:
        tau = tau.unsqueeze(-1)
    return 1.0 - (1.0 - tau) * (1.0 - q_tilde)


def forward_sample(
    x1: torch.Tensor,
    eps: torch.Tensor,
    tau: torch.Tensor,
    q_tilde: torch.Tensor,
) -> torch.Tensor:
    """x_tau = alpha * x1 + (1 - alpha) * eps."""
    alpha = alpha_schedule(tau, q_tilde)
    return alpha * x1 + (1.0 - alpha) * eps


def velocity_target(
    x1: torch.Tensor,
    eps: torch.Tensor,
    q_tilde: torch.Tensor,
) -> torch.Tensor:
    """u_tau(q) = (1 - q) * (x1 - eps). Independent of tau."""
    return (1.0 - q_tilde) * (x1 - eps)


def implied_clean(
    x_tau: torch.Tensor,
    v: torch.Tensor,
    tau: torch.Tensor,
) -> torch.Tensor:
    """x1_hat = x_tau + (1 - tau) v. Recovers x1 when v = u and 1-alpha = (1-tau)(1-q)."""
    while tau.ndim < x_tau.ndim:
        tau = tau.unsqueeze(-1)
    return x_tau + (1.0 - tau) * v
