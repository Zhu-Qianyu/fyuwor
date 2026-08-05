"""Prepare TUM-VI-style stereo image folders + IMU file for ORB-SLAM3."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import cv2
import numpy as np


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.check_call(cmd)


def extract_h264_frames(h264_path: Path, out_dir: Path, max_frames: int | None = None) -> list[Path]:
    """Decode raw H.264 to sequential PNGs (temporary), return paths in order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "%06d.png")
    cmd = ["ffmpeg", "-y", "-i", str(h264_path), "-vsync", "0"]
    if max_frames is not None:
        cmd += ["-frames:v", str(max_frames)]
    cmd.append(pattern)
    _run(cmd)
    return sorted(out_dir.glob("*.png"))


def prepare_tumvi_stereo_imu(
    left_h264: Path,
    right_h264: Path,
    cam_timestamps_csv: Path,
    imu_csv: Path,
    out_dir: Path,
    max_frames: int | None = None,
) -> dict:
    """
    Build ORB-SLAM3 TUM-VI inputs:
      out_dir/mav0/cam0/data/<ts_ns>.png
      out_dir/mav0/cam1/data/<ts_ns>.png
      out_dir/timestamps.txt   # one ns timestamp per line
      out_dir/imu.txt          # ns,gx,gy,gz,ax,ay,az
    """
    out_dir = Path(out_dir)
    left_tmp = out_dir / "_tmp_left"
    right_tmp = out_dir / "_tmp_right"
    cam0 = out_dir / "mav0" / "cam0" / "data"
    cam1 = out_dir / "mav0" / "cam1" / "data"
    cam0.mkdir(parents=True, exist_ok=True)
    cam1.mkdir(parents=True, exist_ok=True)

    left_frames = extract_h264_frames(left_h264, left_tmp, max_frames)
    right_frames = extract_h264_frames(right_h264, right_tmp, max_frames)
    n = min(len(left_frames), len(right_frames))
    left_frames, right_frames = left_frames[:n], right_frames[:n]

    with cam_timestamps_csv.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) < n:
        raise RuntimeError(f"timestamps ({len(rows)}) < frames ({n})")
    ts_ns = [int(r["t_cam_ns"]) for r in rows[:n]]

    for i in range(n):
        name = f"{ts_ns[i]}.png"
        # rewrite as grayscale-capable BGR png with exact timestamp name
        img_l = cv2.imread(str(left_frames[i]), cv2.IMREAD_UNCHANGED)
        img_r = cv2.imread(str(right_frames[i]), cv2.IMREAD_UNCHANGED)
        if img_l is None or img_r is None:
            raise RuntimeError(f"failed to read frame {i}")
        cv2.imwrite(str(cam0 / name), img_l)
        cv2.imwrite(str(cam1 / name), img_r)

    times_path = out_dir / "timestamps.txt"
    times_path.write_text("\n".join(str(t) for t in ts_ns) + "\n", encoding="utf-8")

    imu_path = out_dir / "imu.txt"
    with imu_csv.open(newline="") as fh, imu_path.open("w", encoding="utf-8") as out:
        out.write(
            "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
            "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n"
        )
        reader = csv.DictReader(fh)
        for row in reader:
            t_ns = int(float(row["t_us"]) * 1000.0)
            gx, gy, gz = row["gx_rads"], row["gy_rads"], row["gz_rads"]
            ax, ay, az = row["ax_ms2"], row["ay_ms2"], row["az_ms2"]
            out.write(f"{t_ns},{gx},{gy},{gz},{ax},{ay},{az}\n")

    # cleanup temp sequential extracts
    for p in left_frames + right_frames:
        p.unlink(missing_ok=True)
    left_tmp.rmdir() if left_tmp.exists() and not any(left_tmp.iterdir()) else None
    right_tmp.rmdir() if right_tmp.exists() and not any(right_tmp.iterdir()) else None

    meta = {
        "n_frames": n,
        "timestamps_ns": ts_ns,
        "cam0": str(cam0),
        "cam1": str(cam1),
        "timestamps": str(times_path),
        "imu": str(imu_path),
    }
    np.save(out_dir / "frame_timestamps_ns.npy", np.asarray(ts_ns, dtype=np.int64))
    print(f"Prepared {n} stereo frames -> {out_dir}")
    return meta
