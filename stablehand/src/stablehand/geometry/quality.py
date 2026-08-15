"""Adaptive four-channel quality signal (paper Sec. 3.1, Eqs. 1-4)."""

from __future__ import annotations

import torch

from ..constants import (
    DUAL_DIM,
    LN10,
    NUM_FINGER_JOINTS,
    PALM_RADIUS_MM,
    SL_LEFT,
    SL_RIGHT,
    SL_THETA,
    SL_WRIST,
)
from .rotations import rot6d_to_rotmat, so3_geodesic


def geodesic_angle(r6_obs: torch.Tensor, r6_gt: torch.Tensor) -> torch.Tensor:
    return so3_geodesic(rot6d_to_rotmat(r6_obs), rot6d_to_rotmat(r6_gt))


def component_errors(
    joints_obs: torch.Tensor,
    joints_gt: torch.Tensor,
    r6_obs: torch.Tensor,
    r6_gt: torch.Tensor,
    units: str = "m",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-hand wrist / finger errors in millimetres.

    joints_*: (..., 16, 3) MANO joints, wrist = index 0.
    r6_*:     (..., 6) wrist rotation.

    Eq. 1: e_W = ||j0_bar - j0|| + r0 * geodesic(R_bar, R)
    Eq. 2: e_F = mean_k || R (R_bar)^T (j_bar_k - j_bar_0) - (j_k - j_0) ||
            i.e. finger MPJPE after aligning the observed wrist frame to GT.
    """
    scale = 1000.0 if units == "m" else 1.0
    j_obs = joints_obs * scale
    j_gt = joints_gt * scale

    wrist_t = torch.linalg.norm(j_obs[..., 0, :] - j_gt[..., 0, :], dim=-1)
    wrist_r = PALM_RADIUS_MM * geodesic_angle(r6_obs, r6_gt)
    e_w = wrist_t + wrist_r

    r_obs = rot6d_to_rotmat(r6_obs)
    r_gt = rot6d_to_rotmat(r6_gt)
    align = r_gt @ r_obs.transpose(-1, -2)  # R (R_bar)^T
    rel_obs = j_obs[..., 1:, :] - j_obs[..., :1, :]
    rel_gt = j_gt[..., 1:, :] - j_gt[..., :1, :]
    aligned = (align.unsqueeze(-3) @ rel_obs.unsqueeze(-1)).squeeze(-1)
    e_f = torch.linalg.norm(aligned - rel_gt, dim=-1).mean(dim=-1)
    if e_f.shape[-1:] == (NUM_FINGER_JOINTS,):  # defensive
        e_f = e_f.mean(dim=-1)
    return e_w, e_f


def error_to_quality(error_mm: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Eq. 4: q = exp(-e / sigma)."""
    sigma = torch.as_tensor(sigma, device=error_mm.device, dtype=error_mm.dtype)
    return torch.exp(-error_mm / sigma.clamp_min(1e-6))


def calibrate_sigma(errors_mm: torch.Tensor) -> torch.Tensor:
    """Eq. 3: sigma* = p80(e) / ln(10) so that q=0.1 at the 80th percentile."""
    flat = errors_mm.reshape(-1)
    flat = flat[torch.isfinite(flat)]
    if flat.numel() == 0:
        return torch.tensor(1.0, dtype=errors_mm.dtype)
    p80 = torch.quantile(flat.float(), 0.80)
    return p80 / LN10


def broadcast_quality(q: torch.Tensor) -> torch.Tensor:
    """Broadcast q in [0,1]^{..., 4} onto q_tilde in [0,1]^{..., 108}.

    Channel order: [q_L_W, q_L_F, q_R_W, q_R_F].
    Wrist quality covers (p, r); finger quality covers theta.
    """
    if q.shape[-1] != 4:
        raise ValueError(f"expected 4 quality channels, got {q.shape[-1]}")
    lead = q.shape[:-1]
    q_tilde = q.new_zeros(*lead, DUAL_DIM)
    q_lw, q_lf, q_rw, q_rf = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    q_tilde[..., SL_LEFT][..., SL_WRIST] = q_lw.unsqueeze(-1)
    q_tilde[..., SL_LEFT][..., SL_THETA] = q_lf.unsqueeze(-1)
    q_tilde[..., SL_RIGHT][..., SL_WRIST] = q_rw.unsqueeze(-1)
    q_tilde[..., SL_RIGHT][..., SL_THETA] = q_rf.unsqueeze(-1)
    return q_tilde


def pack_errors(e_w_l, e_f_l, e_w_r, e_f_r) -> torch.Tensor:
    return torch.stack([e_w_l, e_f_l, e_w_r, e_f_r], dim=-1)
