#!/usr/bin/env python3
"""Generate per-frame hand exclusion masks for maskorbslam.

Borrows HaWoR's hand-masked SLAM idea: hands are near-field dynamic objects
in egocentric video, so ORB features on them corrupt tracking and bundle
adjustment. This script produces one CV_8UC1 PNG per frame (255 = hand,
0 = keep), named exactly like the input frame, consumed by
stereo_inertial_tum_vi_masked via System::SetStereoMasks().

Two mask sources, combinable:
  - YOLO hand detector boxes (same detector HaWoR/WiLoR use,
    weights/external/detector.pt), padded and dilated. Works on any camera.
  - HaWoR rendered MANO silhouettes (tracks_*/model_masks.npy), indexed by
    frame order; tighter than boxes but only available for the HaWoR camera
    (left). Merged with OR when provided.

Usage (TUM-VI layout produced by fyuwor.prepare_stereo_imu):
  python gen_hand_masks.py \
    --images tumvi/mav0/cam0/data --out masks/cam0 \
    --detector weights/external/detector.pt \
    [--mano-masks seq/tracks_0_200/model_masks.npy] \
    [--pad 0.15] [--dilate 15] [--conf 0.2]

Run once per camera (cam0 with optional --mano-masks, cam1 without).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def natsorted_paths(folder: Path, pattern: str = "*.png") -> list[Path]:
    # TUM-VI frames are integer-nanosecond names: numeric sort == time order.
    def key(p: Path):
        try:
            return (0, int(p.stem))
        except ValueError:
            return (1, p.stem)

    return sorted(folder.glob(pattern), key=key)


def boxes_to_mask(shape: tuple[int, int], boxes: np.ndarray, pad_frac: float, dilate_px: int) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        px, py = bw * pad_frac, bh * pad_frac
        xa = max(0, int(round(x1 - px)))
        ya = max(0, int(round(y1 - py)))
        xb = min(w - 1, int(round(x2 + px)))
        yb = min(h - 1, int(round(y2 + py)))
        if xb > xa and yb > ya:
            mask[ya:yb + 1, xa:xb + 1] = 255
    if dilate_px > 0 and mask.any():
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        mask = cv2.dilate(mask, kernel)
    return mask


def load_mano_masks(path: Path) -> np.ndarray:
    """HaWoR tracks_*/model_masks.npy: (T, H, W) bool, frame order."""
    masks = np.load(path, allow_pickle=True)
    masks = np.asarray(masks)
    if masks.ndim != 3:
        raise ValueError(f"expected (T,H,W) mano masks, got {masks.shape}")
    return masks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True, help="Frame folder (TUM-VI mav0/camX/data)")
    ap.add_argument("--out", type=Path, required=True, help="Output mask folder")
    ap.add_argument("--detector", type=Path, default=None,
                    help="YOLO hand detector weights (WiLoR/HaWoR detector.pt); omit to use --mano-masks only")
    ap.add_argument("--mano-masks", type=Path, default=None,
                    help="Optional HaWoR model_masks.npy (frame order must match --images order)")
    ap.add_argument("--conf", type=float, default=0.2, help="Detector confidence threshold")
    ap.add_argument("--pad", type=float, default=0.15, help="Box padding as a fraction of box size")
    ap.add_argument("--dilate", type=int, default=15, help="Mask dilation radius in pixels (also applied to MANO masks)")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    if args.detector is None and args.mano_masks is None:
        ap.error("need --detector and/or --mano-masks")

    frames = natsorted_paths(args.images)
    if args.max_frames is not None:
        frames = frames[: args.max_frames]
    if not frames:
        raise SystemExit(f"no frames in {args.images}")
    args.out.mkdir(parents=True, exist_ok=True)

    mano = None
    if args.mano_masks is not None:
        mano = load_mano_masks(args.mano_masks)
        if len(mano) < len(frames):
            print(f"WARNING: mano masks ({len(mano)}) < frames ({len(frames)}); "
                  "remaining frames get detector-only masks")

    model = None
    if args.detector is not None:
        from ultralytics import YOLO
        model = YOLO(str(args.detector))

    dilate_kernel = None
    if args.dilate > 0:
        dilate_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * args.dilate + 1, 2 * args.dilate + 1))

    n_hand = 0
    for i, frame in enumerate(frames):
        img = cv2.imread(str(frame), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"failed to read {frame}")
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        if model is not None:
            results = model(img, conf=args.conf, verbose=False)
            boxes = results[0].boxes.xyxy.cpu().numpy()
            if len(boxes):
                mask |= boxes_to_mask((h, w), boxes, args.pad, 0)

        if mano is not None and i < len(mano):
            m = mano[i]
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            mask |= (m > 0).astype(np.uint8) * 255

        if dilate_kernel is not None and mask.any():
            mask = cv2.dilate(mask, dilate_kernel)

        if mask.any():
            n_hand += 1
        cv2.imwrite(str(args.out / f"{frame.stem}.png"), mask)
        if (i + 1) % 50 == 0 or i + 1 == len(frames):
            print(f"  {i + 1}/{len(frames)} masks written ({n_hand} with hands)")

    print(f"Done: {len(frames)} masks -> {args.out} ({n_hand} frames contain hands)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
