"""Training objectives (Eqs. 5-10)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..constants import LAMBDA_SMOOTH, LAMBDA_W, LAMBDA_WRIST, SL_LEFT, SL_P, SL_RIGHT
from .schedule import implied_clean, velocity_target


def log1p_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Eq. 5: MSE on log(1 + e) over valid entries."""
    diff = (torch.log1p(pred) - torch.log1p(target)).pow(2)
    if valid is None:
        return diff.mean()
    valid = valid.expand_as(diff)
    denom = valid.float().sum().clamp_min(1.0)
    return (diff * valid.float()).sum() / denom


def wasserstein1_1d(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Eq. 6: closed-form 1D W1 between empirical log(1+e) samples."""
    if valid is not None:
        pred = pred[valid]
        target = target[valid]
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    n = min(pred.numel(), target.numel())
    if n == 0:
        return pred.new_zeros(())
    pred = pred[:n]
    target = target[:n]
    return (torch.sort(torch.log1p(pred)).values - torch.sort(torch.log1p(target)).values).abs().mean()


def quality_network_loss(
    e_hat: torch.Tensor,
    e_gt: torch.Tensor,
    valid: torch.Tensor | None = None,
    lambda_w: float = LAMBDA_W,
) -> dict[str, torch.Tensor]:
    mse = log1p_mse(e_hat, e_gt, valid)
    w1 = wasserstein1_1d(e_hat, e_gt, valid)
    return {"loss": mse + lambda_w * w1, "l_mse": mse, "l_w": w1}


def flow_matching_loss(v_pred: torch.Tensor, x1: torch.Tensor, eps: torch.Tensor, q_tilde: torch.Tensor) -> torch.Tensor:
    """Eq. 9."""
    return F.mse_loss(v_pred, velocity_target(x1, eps, q_tilde))


def smoothness_loss(x1_hat: torch.Tensor) -> torch.Tensor:
    """Eq. 10: second-order temporal smoothness, mean over t=2..T-1."""
    if x1_hat.shape[-2] < 3:
        return x1_hat.new_zeros(())
    acc = x1_hat[..., :-2, :] - 2.0 * x1_hat[..., 1:-1, :] + x1_hat[..., 2:, :]
    return acc.pow(2).mean()


def wrist_translation_loss(x1_hat: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Eq. 10: L2 on the 3D wrist translation of both hands."""
    pred = torch.cat(
        [x1_hat[..., SL_LEFT][..., SL_P], x1_hat[..., SL_RIGHT][..., SL_P]], dim=-1
    )
    gt = torch.cat([x1[..., SL_LEFT][..., SL_P], x1[..., SL_RIGHT][..., SL_P]], dim=-1)
    return F.mse_loss(pred, gt)


def dit_total_loss(
    v_pred: torch.Tensor,
    x_tau: torch.Tensor,
    tau: torch.Tensor,
    x1: torch.Tensor,
    eps: torch.Tensor,
    q_tilde: torch.Tensor,
    lambda_smooth: float = LAMBDA_SMOOTH,
    lambda_wrist: float = LAMBDA_WRIST,
) -> dict[str, torch.Tensor]:
    l_fm = flow_matching_loss(v_pred, x1, eps, q_tilde)
    x1_hat = implied_clean(x_tau, v_pred, tau)
    l_s = smoothness_loss(x1_hat)
    l_w = wrist_translation_loss(x1_hat, x1)
    return {
        "loss": l_fm + lambda_smooth * l_s + lambda_wrist * l_w,
        "l_fm": l_fm,
        "l_smooth": l_s,
        "l_wrist": l_w,
    }
