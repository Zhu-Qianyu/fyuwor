"""Cached T=150 clip dataset. Training never touches raw video."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from ..constants import CLIP_LEN, DUAL_DIM, HAND_OBS_COND_DIM, SCENE_DIM
from ..geometry.quality import broadcast_quality, error_to_quality


class CachedClipDataset(Dataset):
    """Each item is an .npz produced by the preprocess scripts.

    Required keys:
      x1:          (T, 108) GT world-space dual-hand motion
      y_bar:       (T, 108) world-space WiLoR observation
      delta:       (T, 2)   detection flags
      g:           (T, 9)   camera pose
      scene:       (T, 3072)
      feat_l/r:    (T, 1280)
      e_gt:        (T, 4)   GT component errors in mm (optional for inference)
      valid:       (T, 2)   GT-valid hand flags
    """

    def __init__(self, cache_dir: str | Path, split: str = "train"):
        self.cache_dir = Path(cache_dir)
        split_file = self.cache_dir / f"{split}.txt"
        if split_file.exists():
            names = [ln.strip() for ln in split_file.read_text().splitlines() if ln.strip()]
            self.files = [self.cache_dir / n for n in names]
        else:
            self.files = sorted(self.cache_dir.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"no clips in {self.cache_dir} (split={split})")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        data = np.load(self.files[idx], allow_pickle=False)
        out: dict[str, torch.Tensor] = {}
        for key in data.files:
            out[key] = torch.from_numpy(np.asarray(data[key])).float()
        t = out["x1"].shape[0]
        if t != CLIP_LEN:
            out = {k: _pad_or_crop(v, CLIP_LEN) for k, v in out.items()}
        return out


def _pad_or_crop(v: torch.Tensor, t: int) -> torch.Tensor:
    if v.dim() == 0:
        return v
    cur = v.shape[0]
    if cur == t:
        return v
    if cur > t:
        return v[:t]
    pad = [0, 0] * (v.dim() - 1) + [0, t - cur]
    return torch.nn.functional.pad(v, pad)


def pack_condition(sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    y = sample["y_bar"]
    z_l = torch.cat([y[..., :54], sample["feat_l"]], dim=-1)
    z_r = torch.cat([y[..., 54:], sample["feat_r"]], dim=-1)
    assert z_l.shape[-1] == HAND_OBS_COND_DIM
    return {"z_l": z_l, "z_r": z_r, "scene": sample["scene"], "cam": sample["g"]}


def dummy_batch(
    batch: int = 2,
    t: int = CLIP_LEN,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Synthetic batch for smoke tests / dummy training."""
    g = torch.Generator()
    g.manual_seed(0)
    x1 = torch.randn(batch, t, DUAL_DIM, generator=g)
    y_bar = x1 + 0.05 * torch.randn(batch, t, DUAL_DIM, generator=g)
    delta = (torch.rand(batch, t, 2, generator=g) > 0.15).float()
    q = torch.rand(batch, t, 4, generator=g) * delta.repeat_interleave(2, dim=-1)
    e_gt = -torch.log(q.clamp(min=1e-3)) * 20.0
    return {
        "x1": x1.to(device),
        "y_bar": y_bar.to(device),
        "delta": delta.to(device),
        "g": torch.randn(batch, t, 9, generator=g).to(device),
        "scene": torch.randn(batch, t, SCENE_DIM, generator=g).to(device),
        "feat_l": torch.randn(batch, t, 1280, generator=g).to(device),
        "feat_r": torch.randn(batch, t, 1280, generator=g).to(device),
        "q": q.to(device),
        "q_tilde": broadcast_quality(q).to(device),
        "e_gt": e_gt.to(device),
        "valid": delta.to(device),
    }


def quality_from_sample(
    sample: dict[str, torch.Tensor],
    sigma: torch.Tensor,
    qn: Any | None = None,
) -> torch.Tensor:
    if qn is None:
        if "e_gt" in sample:
            e = sample["e_gt"]
            q = error_to_quality(e, sigma.reshape(1, 1, 4) if sigma.numel() == 4 else _sigma4(sigma))
        else:
            q = sample["q"]
    else:
        q = qn.predict_quality(sample["y_bar"], sample["delta"], sample["g"], sigma)
    return q


def _sigma4(sigma: torch.Tensor) -> torch.Tensor:
    if sigma.numel() == 2:
        w, f = sigma.reshape(2)
        return torch.stack([w, f, w, f])
    return sigma
