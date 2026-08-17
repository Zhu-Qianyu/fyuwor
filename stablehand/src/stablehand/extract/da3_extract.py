"""Depth Anything 3 camera pose + 3072-D scene token.

Paper: frozen geometry model G produces g_t in R^9 (6D rot + trans) and
s_t in R^3072. DA3-Giant backbone dim is 1536, so we concatenate the
per-frame camera token with mean-pooled patch tokens (1536+1536=3072).

Default checkpoint: depth-anything/DA3NESTED-GIANT-LARGE (metric scale + pose).
One 150-frame clip costs ~17 s on H100 (paper Table 9). Use sliding windows
if VRAM is below 40 GB.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..constants import CAM_POSE_DIM, SCENE_DIM
from ..geometry.world import w2c_to_cam_pose9


def load_da3(model_id: str = "depth-anything/DA3NESTED-GIANT-LARGE", device: str = "cuda"):
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise ImportError(
            "Install Depth Anything 3 in the stablehand conda env:\n"
            "  pip install xformers torch torchvision\n"
            "  pip install -e /path/to/Depth-Anything-3"
        ) from exc
    model = DepthAnything3.from_pretrained(model_id)
    return model.to(device)


def extrinsics_to_g(extrinsics: np.ndarray) -> np.ndarray:
    """DA3 extrinsics (N, 3, 4) OpenCV w2c -> g (N, 9)."""
    r = torch.from_numpy(extrinsics[:, :3, :3].astype(np.float32))
    t = torch.from_numpy(extrinsics[:, :3, 3].astype(np.float32))
    return w2c_to_cam_pose9(r, t).numpy().astype(np.float32)


def scene_token_from_features(cam_tok: torch.Tensor, patch_tok: torch.Tensor) -> torch.Tensor:
    """cam_tok (B, 1536), patch_tok (B, N, 1536) -> (B, 3072)."""
    pooled = patch_tok.mean(dim=1)
    cat = torch.cat([cam_tok, pooled], dim=-1)
    if cat.shape[-1] != SCENE_DIM:
        # Project / pad if a different DA3 variant is used.
        if cat.shape[-1] > SCENE_DIM:
            cat = cat[..., :SCENE_DIM]
        else:
            cat = torch.nn.functional.pad(cat, (0, SCENE_DIM - cat.shape[-1]))
    return cat


def infer_clip_poses(
    image_paths: list[str],
    model: Any,
    window: int = 16,
) -> dict[str, np.ndarray]:
    """Run DA3 in sliding windows and return g (T,9) plus a placeholder scene token.

    If the installed DA3 build exposes encoder tokens, replace the Fourier
    fallback in `scene_from_pose` with `scene_token_from_features`.
    """
    t = len(image_paths)
    g_all = np.zeros((t, CAM_POSE_DIM), np.float32)
    scene = np.zeros((t, SCENE_DIM), np.float32)
    for start in range(0, t, window):
        chunk = image_paths[start : start + window]
        pred = model.inference(chunk)
        g_all[start : start + len(chunk)] = extrinsics_to_g(pred.extrinsics)
        scene[start : start + len(chunk)] = scene_from_pose(
            g_all[start : start + len(chunk)],
            getattr(pred, "depth", None),
        )
    return {"g": g_all, "scene": scene}


def scene_from_pose(g: np.ndarray, depth: np.ndarray | None) -> np.ndarray:
    """Deterministic 3072-D fallback: Fourier features of g (+ depth stats).

    This is a paper-gap fallback. Prefer encoder tokens when available so the
    DiT sees the same geometry embedding family as the paper.
    """
    t = g.shape[0]
    out = np.zeros((t, SCENE_DIM), np.float32)
    freqs = (2.0 ** np.arange(0, 8)).astype(np.float32)
    for i in range(t):
        vec = [g[i]]
        if depth is not None:
            d = np.asarray(depth[i]).reshape(-1)
            vec.append(np.array([d.mean(), d.std(), np.median(d)], np.float32))
        raw = np.concatenate(vec)
        feats = []
        for f in freqs:
            feats.append(np.sin(raw * f))
            feats.append(np.cos(raw * f))
        cat = np.concatenate(feats).astype(np.float32)
        out[i, : min(SCENE_DIM, cat.size)] = cat[:SCENE_DIM]
    return out


def write_da3_cache(out_npz: str | Path, g: np.ndarray, scene: np.ndarray) -> None:
    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, g=g, scene=scene)
