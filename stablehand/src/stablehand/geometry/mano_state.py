"""Pack / unpack the 54-D per-hand state and (optionally) decode MANO joints."""

from __future__ import annotations

from pathlib import Path

import torch

from ..constants import HAND_DIM, NUM_MANO_JOINTS, P_DIM, R_DIM, THETA_DIM
from .rotations import rot6d_to_rotmat


def split_hand(state54: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return state54[..., :P_DIM], state54[..., P_DIM : P_DIM + R_DIM], state54[..., P_DIM + R_DIM :]


def split_dual(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x[..., :HAND_DIM], x[..., HAND_DIM:]


class ManoJointDecoder:
    """Decode 16 MANO joints from (p, r6, theta). Requires smplx + MANO pkl.

    Left hands use the official mirrored MANO_LEFT model. If MANO files are
    missing, call sites should use dataset-provided joints instead.
    """

    def __init__(self, mano_dir: str | Path, device: str | torch.device = "cpu"):
        try:
            import smplx
        except ImportError as exc:
            raise ImportError("pip install smplx to decode MANO joints") from exc
        mano_dir = Path(mano_dir)
        self.right = smplx.MANO(
            str(mano_dir), is_rhand=True, use_pca=False, flat_hand_mean=False
        ).to(device)
        self.left = smplx.MANO(
            str(mano_dir), is_rhand=False, use_pca=False, flat_hand_mean=False
        ).to(device)
        self.device = device

    @torch.no_grad()
    def joints(self, state54: torch.Tensor, is_right: bool, betas: torch.Tensor | None = None) -> torch.Tensor:
        """state54 (..., 54) metres -> joints (..., 16, 3) metres."""
        lead = state54.shape[:-1]
        s = state54.reshape(-1, HAND_DIM)
        p, r6, theta = split_hand(s)
        rot = rot6d_to_rotmat(r6)
        layer = self.right if is_right else self.left
        if betas is None:
            betas = torch.zeros(s.shape[0], 10, device=s.device, dtype=s.dtype)
        else:
            betas = betas.reshape(-1, 10)
        out = layer(
            global_orient=rot.reshape(-1, 1, 3, 3),
            hand_pose=theta.reshape(-1, 15, 3),
            betas=betas,
            transl=p,
            pose2rot=False,
        )
        j = out.joints[:, :NUM_MANO_JOINTS]
        return j.reshape(*lead, NUM_MANO_JOINTS, 3)
