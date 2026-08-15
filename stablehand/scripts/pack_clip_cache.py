#!/usr/bin/env python3
"""Pack one T=150 clip into the npz schema consumed by CachedClipDataset.

Call this after you have:
  - GT world MANO state x1 (T, 108)
  - WiLoR world observation y_bar (T, 108), delta (T, 2), feat_l/r (T, 1280)
  - DA3 g (T, 9), scene (T, 3072)
  - GT component errors e_gt (T, 4) in mm
  - valid (T, 2)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from stablehand.constants import CLIP_LEN, DUAL_DIM, SCENE_DIM, WILOR_FEAT_DIM


REQUIRED = {
    "x1": (CLIP_LEN, DUAL_DIM),
    "y_bar": (CLIP_LEN, DUAL_DIM),
    "delta": (CLIP_LEN, 2),
    "g": (CLIP_LEN, 9),
    "scene": (CLIP_LEN, SCENE_DIM),
    "feat_l": (CLIP_LEN, WILOR_FEAT_DIM),
    "feat_r": (CLIP_LEN, WILOR_FEAT_DIM),
    "e_gt": (CLIP_LEN, 4),
    "valid": (CLIP_LEN, 2),
}


def pack(out_path: str, arrays: dict[str, np.ndarray]) -> None:
    payload = {}
    for key, shape in REQUIRED.items():
        if key not in arrays:
            raise KeyError(f"missing {key}")
        arr = np.asarray(arrays[key], dtype=np.float32)
        if arr.shape != shape:
            raise ValueError(f"{key} expected {shape}, got {arr.shape}")
        payload[key] = arr
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src-npz", required=True, help="npz that already contains the required keys")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    data = np.load(args.src_npz)
    pack(args.out, {k: data[k] for k in REQUIRED})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
