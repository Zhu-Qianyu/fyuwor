"""Quality-aware ODE initialization and Euler integration (Eq. 11)."""

from __future__ import annotations

from typing import Callable

import torch

from .schedule import alpha_schedule


def quality_aware_init(y_bar: torch.Tensor, q_tilde: torch.Tensor, eps: torch.Tensor | None = None) -> torch.Tensor:
    """x0 = q * y_bar + (1 - q) * eps. Matches training-time x_tau at tau=0 (alpha=q)."""
    if eps is None:
        eps = torch.randn_like(y_bar)
    return q_tilde * y_bar + (1.0 - q_tilde) * eps


def euler_integrate(
    v_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x0: torch.Tensor,
    n_steps: int = 20,
) -> torch.Tensor:
    """Integrate dx/dtau = v(x, tau) from 0 to 1 with `n_steps` Euler steps."""
    dt = 1.0 / n_steps
    x = x0
    for i in range(n_steps):
        tau = x.new_full((x.shape[0],), i * dt)
        x = x + dt * v_fn(x, tau)
    return x


def assert_init_matches_forward(y_bar: torch.Tensor, q_tilde: torch.Tensor, eps: torch.Tensor) -> None:
    """Sanity: alpha(0, q)=q so forward_sample(tau=0) == quality_aware_init."""
    tau0 = y_bar.new_zeros(())
    alpha0 = alpha_schedule(tau0, q_tilde)
    if not torch.allclose(alpha0, q_tilde, atol=1e-6):
        raise AssertionError("alpha(0, q) must equal q")
    x0 = quality_aware_init(y_bar, q_tilde, eps)
    x_fwd = alpha0 * y_bar + (1.0 - alpha0) * eps
    if not torch.allclose(x0, x_fwd, atol=1e-6):
        raise AssertionError("init must match the training-time forward at tau=0")
