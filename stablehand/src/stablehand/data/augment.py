"""Quality-consistent observation augmentation (paper Appendix E)."""

from __future__ import annotations

import torch

from ..constants import SL_P, SL_R, SL_THETA
from ..geometry.rotations import rot6d_to_rotmat, so3_geodesic


PERTURB_TYPES = ("gaussian", "depth_scale", "wrist_rot", "finger_lock", "hand_dropout")


def apply_perturbation(
    y_hand: torch.Tensor,
    q_hand: torch.Tensor,
    delta: torch.Tensor,
    sigma_w: float,
    sigma_f: float,
    apply_prob: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perturb one hand clip.

    y_hand: (T, 54), q_hand: (T, 2) = (q_W, q_F), delta: (T,)
    With probability 1/2 leave unchanged; else sample one of five types.
    """
    if torch.rand(()) > apply_prob:
        return y_hand, q_hand, delta

    kind = PERTURB_TYPES[int(torch.randint(0, len(PERTURB_TYPES), ()))]
    y = y_hand.clone()
    q = q_hand.clone()
    d = delta.clone()
    t = y.shape[0]
    device = y.device

    if kind == "gaussian":
        sig = float(torch.tensor([1e-2, 2e-2, 5e-2])[torch.randint(0, 3, ())])
        noise = torch.randn_like(y) * sig
        y = y + noise
        # Approximate Delta e: translation mm + finger aa; attenuate both channels.
        de_w = (noise[..., SL_P].norm(dim=-1) * 1000.0).clamp_min(0)
        de_f = (noise[..., SL_THETA].abs().mean(dim=-1) * 1000.0).clamp_min(0)
        q[..., 0] = q[..., 0] * torch.exp(-de_w / sigma_w)
        q[..., 1] = q[..., 1] * torch.exp(-de_f / sigma_f)

    elif kind == "depth_scale":
        s = float(torch.empty(()).uniform_(0.5, 2.0))
        p0 = y[..., SL_P].clone()
        y[..., SL_P] = p0 * s
        de_w = ((y[..., SL_P] - p0).norm(dim=-1) * 1000.0).clamp_min(0)
        q[..., 0] = q[..., 0] * torch.exp(-de_w / sigma_w)

    elif kind == "wrist_rot":
        sig_r = 0.05
        y[..., SL_R] = y[..., SL_R] + torch.randn_like(y[..., SL_R]) * sig_r
        # geodesic between original and perturbed 6D
        th = so3_geodesic(rot6d_to_rotmat(y_hand[..., SL_R]), rot6d_to_rotmat(y[..., SL_R]))
        q[..., 0] = q[..., 0] * torch.exp(-th / sig_r)

    elif kind == "finger_lock":
        length = int(torch.randint(5, 31, ()))
        start = int(torch.randint(0, max(1, t - length + 1), ()))
        y[start : start + length, SL_THETA] = 0
        q[start : start + length, 1] = 0

    elif kind == "hand_dropout":
        length = int(torch.randint(5, 31, ()))
        start = int(torch.randint(0, max(1, t - length + 1), ()))
        y[start : start + length] = 0
        q[start : start + length] = 0
        d[start : start + length] = 0

    _ = device
    return y, q, d
