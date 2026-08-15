"""Per-frame WiLoR observations -> camera-frame MANO y (54) + feat (1280) + delta.

Requires a local clone of https://github.com/rolpotamias/WiLoR and MANO_RIGHT.pkl.
The 1280-D feature is the ViT-H pose token (paper f^h_t). If the hook cannot
find it, we store zeros and print a warning — QN does not use f, DiT does.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..constants import HAND_DIM, WILOR_FEAT_DIM
from ..geometry.rotations import axis_angle_to_rotmat, rotmat_to_rot6d


def _maybe_import_wilor(wilor_root: str | Path):
    root = Path(wilor_root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from wilor.models import WiLoR, load_wilor  # type: ignore
        return WiLoR, load_wilor
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "WiLoR is not importable. Clone https://github.com/rolpotamias/WiLoR "
            "and pass --wilor-root. Official env: conda create -n wilor python=3.10"
        ) from exc


def mano_aa_to_state54(global_orient: np.ndarray, hand_pose: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """Pack (aa wrist 3, aa fingers 45, trans 3) into (p3, r6, theta45)."""
    go = torch.from_numpy(np.asarray(global_orient, dtype=np.float32)).reshape(3)
    hp = torch.from_numpy(np.asarray(hand_pose, dtype=np.float32)).reshape(45)
    p = torch.from_numpy(np.asarray(trans, dtype=np.float32)).reshape(3)
    r6 = rotmat_to_rot6d(axis_angle_to_rotmat(go))
    return torch.cat([p, r6, hp], dim=-1).numpy().astype(np.float32)


def empty_hand() -> tuple[np.ndarray, np.ndarray, float]:
    return np.zeros((HAND_DIM,), np.float32), np.zeros((WILOR_FEAT_DIM,), np.float32), 0.0


class WiLoRExtractor:
    """Thin wrapper. See scripts/extract_wilor.py for the CLI."""

    def __init__(self, wilor_root: str, ckpt: str, detector: str, device: str = "cuda"):
        self.device = device
        self.wilor_root = wilor_root
        self.ckpt = ckpt
        self.detector = detector
        self._model = None
        self._feat: torch.Tensor | None = None

    def load(self) -> None:
        # Deferred: the official WiLoR demo constructs detector + model.
        # Users should follow stablehand/README.md section 4.
        if not Path(self.ckpt).exists():
            raise FileNotFoundError(self.ckpt)

    def extract_image(self, image_bgr: np.ndarray) -> dict[str, Any]:
        """Return left/right y (54), feat (1280), delta. Missing hand -> zeros + delta=0."""
        raise NotImplementedError(
            "Wire this to your local WiLoR demo (see README §4). "
            "Expected outputs per hand: global_orient (1,3), hand_pose (15,3), "
            "pred_cam_t_full (3,), pose-token feature (1280,), is_right flag."
        )
