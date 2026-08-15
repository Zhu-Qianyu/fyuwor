"""Camera-frame MANO -> world-frame MANO using DA3 / SLAM camera pose."""

from __future__ import annotations

import torch

from ..constants import HAND_DIM, P_DIM, R_DIM
from .rotations import rot6d_to_rotmat, rotmat_to_rot6d


def w2c_to_cam_pose9(r_w2c: torch.Tensor, t_w2c: torch.Tensor) -> torch.Tensor:
    """OpenCV/DA3 w2c (R, t) -> g = [rot6d(R_c2w), t_c2w] in R^9.

    X_cam = R_w2c X_world + t_w2c, so R_c2w = R_w2c^T, t_c2w = -R_w2c^T t_w2c.
    """
    r_c2w = r_w2c.transpose(-1, -2)
    t_c2w = -(r_c2w @ t_w2c.unsqueeze(-1)).squeeze(-1)
    return torch.cat([rotmat_to_rot6d(r_c2w), t_c2w], dim=-1)


def split_cam_pose9(g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """g (..., 9) -> R_c2w (..., 3, 3), t_c2w (..., 3)."""
    r = rot6d_to_rotmat(g[..., :6])
    t = g[..., 6:9]
    return r, t


def camera_to_world_mano(y_cam: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Transform per-hand camera-frame MANO (..., 54) into the world frame.

    p_w = R_c2w p_c + t_c2w
    R_w = R_c2w R_c
    theta is local and unchanged.
    """
    if y_cam.shape[-1] != HAND_DIM:
        raise ValueError(f"expected last dim {HAND_DIM}, got {y_cam.shape[-1]}")
    r_c2w, t_c2w = split_cam_pose9(g)
    p_c = y_cam[..., :P_DIM]
    r_c = rot6d_to_rotmat(y_cam[..., P_DIM : P_DIM + R_DIM])
    theta = y_cam[..., P_DIM + R_DIM :]
    p_w = (r_c2w @ p_c.unsqueeze(-1)).squeeze(-1) + t_c2w
    r_w = rotmat_to_rot6d(r_c2w @ r_c)
    return torch.cat([p_w, r_w, theta], dim=-1)


def transform_joints_cam_to_world(joints_cam: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """( ..., J, 3 ) camera joints -> world joints with the same g (c2w)."""
    r_c2w, t_c2w = split_cam_pose9(g)
    return (r_c2w.unsqueeze(-3) @ joints_cam.unsqueeze(-1)).squeeze(-1) + t_c2w.unsqueeze(-2)
