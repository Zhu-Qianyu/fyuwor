"""Write a tiny cached-clip dataset so the train/eval loop can be smoke-tested."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..constants import CLIP_LEN, DUAL_DIM, SCENE_DIM, WILOR_FEAT_DIM


def write_dummy_cache(root: str | Path, n_train: int = 8, n_val: int = 2, t: int = CLIP_LEN) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    names_train, names_val = [], []
    rng = np.random.default_rng(42)
    for i in range(n_train + n_val):
        x1 = rng.normal(size=(t, DUAL_DIM)).astype(np.float32) * 0.1
        y_bar = x1 + rng.normal(size=(t, DUAL_DIM)).astype(np.float32) * 0.02
        delta = (rng.random((t, 2)) > 0.1).astype(np.float32)
        e_gt = rng.random((t, 4)).astype(np.float32) * 40.0
        e_gt[delta[:, 0] == 0, 0:2] = 200.0
        e_gt[delta[:, 1] == 0, 2:4] = 200.0
        payload = {
            "x1": x1,
            "y_bar": y_bar,
            "delta": delta,
            "g": rng.normal(size=(t, 9)).astype(np.float32),
            "scene": rng.normal(size=(t, SCENE_DIM)).astype(np.float32) * 0.01,
            "feat_l": rng.normal(size=(t, WILOR_FEAT_DIM)).astype(np.float32) * 0.01,
            "feat_r": rng.normal(size=(t, WILOR_FEAT_DIM)).astype(np.float32) * 0.01,
            "e_gt": e_gt,
            "valid": delta,
        }
        name = f"dummy_{i:04d}.npz"
        np.savez_compressed(root / name, **payload)
        (names_train if i < n_train else names_val).append(name)
    (root / "train.txt").write_text("\n".join(names_train) + "\n")
    (root / "val.txt").write_text("\n".join(names_val) + "\n")
    return root
