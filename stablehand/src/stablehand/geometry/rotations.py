"""Rotation helpers. 6D convention matches HaMeR/WiLoR: first two columns of R."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rot6d_to_rotmat(x: torch.Tensor) -> torch.Tensor:
    """( ..., 6 ) -> ( ..., 3, 3 ). Zhou et al. CVPR 2019, column convention."""
    shape = x.shape[:-1]
    x = x.reshape(-1, 3, 2)
    a1 = x[:, :, 0]
    a2 = x[:, :, 1]
    b1 = F.normalize(a1, dim=-1)
    proj = (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(a2 - proj, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1).reshape(*shape, 3, 3)


def rotmat_to_rot6d(r: torch.Tensor) -> torch.Tensor:
    """( ..., 3, 3 ) -> ( ..., 6 ): flatten the first two columns."""
    return r[..., :, :2].contiguous().reshape(*r.shape[:-2], 6)


def axis_angle_to_rotmat(rot_vecs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Rodrigues formula. ( ..., 3 ) -> ( ..., 3, 3 )."""
    shape = rot_vecs.shape[:-1]
    rot_vecs = rot_vecs.reshape(-1, 3)
    angle = torch.norm(rot_vecs + eps, dim=-1, keepdim=True)
    axis = rot_vecs / angle
    cos = torch.cos(angle)[..., None]
    sin = torch.sin(angle)[..., None]
    rx, ry, rz = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(rx)
    k = torch.stack(
        [zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=-1
    ).reshape(-1, 3, 3)
    ident = torch.eye(3, device=rot_vecs.device, dtype=rot_vecs.dtype).unsqueeze(0)
    rot = ident + sin * k + (1.0 - cos) * (k @ k)
    return rot.reshape(*shape, 3, 3)


def so3_geodesic(r_a: torch.Tensor, r_b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Geodesic angle arccos((tr(Ra^T Rb) - 1) / 2). Returns radians, shape (...)."""
    r = r_a.transpose(-1, -2) @ r_b
    trace = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]
    # Clamp only the illegal |cos|>1 region; do not push identity away from 1.
    cos = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.acos(cos)
