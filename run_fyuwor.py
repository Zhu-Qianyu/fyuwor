#!/usr/bin/env python3
"""
fyuwor pipeline entry (does NOT modify the original HaWoR repo).

Flow:
  1) HaWoR detect + track + camera-space MANO  (copied hawor/lib/scripts)
  2) ORB-SLAM3 Stereo-Inertial camera poses     (thirdparty/ORB_SLAM3)
  3) Write HaWoR-compatible SLAM npz (scale=1)
  4) HaWoR world transform + motion infiller + 21-joint export
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Prefer WSL CUDA library path (harmless elsewhere)
os.environ.setdefault("LD_LIBRARY_PATH", "")
if "/usr/lib/wsl/lib" not in os.environ["LD_LIBRARY_PATH"]:
    os.environ["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib:" + os.environ["LD_LIBRARY_PATH"]


def parse_args():
    p = argparse.ArgumentParser(description="fyuwor = HaWoR hands + ORB-SLAM3 poses")
    p.add_argument("--video_path", type=str, required=True, help="Left-eye mp4/h264 used by HaWoR hand branch")
    p.add_argument("--right_video", type=str, required=True, help="Right-eye h264/mp4 for ORB-SLAM3")
    p.add_argument("--calib", type=str, required=True, help="Stereo+IMU calib.yaml")
    p.add_argument("--cam_timestamps", type=str, required=True, help="cam_timestamps.csv")
    p.add_argument("--imu", type=str, required=True, help="imu.csv")
    p.add_argument("--img_focal", type=float, required=True, help="Left fx in pixels for HaWoR")
    p.add_argument("--img_cx", type=float, default=None)
    p.add_argument("--img_cy", type=float, default=None)
    p.add_argument("--max_frames", type=int, default=None, help="Optional preview limit for ORB data prep")
    p.add_argument("--checkpoint", type=str, default=str(ROOT / "weights/hawor/checkpoints/hawor.ckpt"))
    p.add_argument("--infiller_weight", type=str, default=str(ROOT / "weights/hawor/checkpoints/infiller.pt"))
    p.add_argument("--input_type", type=str, default="file")
    p.add_argument("--skip_orb", action="store_true", help="Reuse existing SLAM npz if present")
    return p.parse_args()


def main():
    args = parse_args()
    from scripts.scripts_test_video.detect_track_video import detect_track_video
    from scripts.scripts_test_video.hawor_video import hawor_motion_estimation, hawor_infiller
    from fyuwor.orb_slam import run_orb_stereo_inertial
    import yaml

    # HaWoR hand branch (copied code)
    start_idx, end_idx, seq_folder, imgfiles = detect_track_video(args)
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    frame_chunks_all, img_focal = hawor_motion_estimation(args, start_idx, end_idx, seq_folder)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    slam_path = Path(seq_folder) / "SLAM" / f"hawor_slam_w_scale_{start_idx}_{end_idx}.npz"
    if args.skip_orb and slam_path.is_file():
        print(f"Reusing existing SLAM: {slam_path}")
    else:
        with open(args.calib, encoding="utf-8") as fh:
            calib = yaml.safe_load(fh)
        cx = args.img_cx if args.img_cx is not None else float(calib["left"]["K"][0][2])
        cy = args.img_cy if args.img_cy is not None else float(calib["left"]["K"][1][2])
        run_orb_stereo_inertial(
            left_h264=Path(args.video_path),
            right_h264=Path(args.right_video),
            calib_yaml=Path(args.calib),
            cam_timestamps_csv=Path(args.cam_timestamps),
            imu_csv=Path(args.imu),
            work_dir=Path(seq_folder) / "orb_slam3",
            img_focal=float(img_focal if img_focal is not None else args.img_focal),
            img_center=(cx, cy),
            hawor_slam_out=slam_path,
            max_frames=args.max_frames,
        )

    pred_trans, pred_rot, pred_hand_pose, pred_betas, pred_valid = hawor_infiller(
        args, start_idx, end_idx, frame_chunks_all
    )
    print("fyuwor finished")
    print(f"  seq_folder: {seq_folder}")
    print(f"  slam: {slam_path}")
    print(f"  world_space_res.pth / mano_21joints_world.json written by hawor_infiller")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
