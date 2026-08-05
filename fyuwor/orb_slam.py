"""Run ORB-SLAM3 Stereo-Inertial and emit HaWoR-compatible SLAM npz."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from fyuwor.calib_to_orb_yaml import write_orb_stereo_inertial_yaml
from fyuwor.orb_to_hawor_npz import write_hawor_slam_npz
from fyuwor.prepare_stereo_imu import prepare_tumvi_stereo_imu


def default_orb_root() -> Path:
    return Path(__file__).resolve().parents[1] / "thirdparty" / "ORB_SLAM3"


def run_orb_stereo_inertial(
    left_h264: Path,
    right_h264: Path,
    calib_yaml: Path,
    cam_timestamps_csv: Path,
    imu_csv: Path,
    work_dir: Path,
    img_focal: float,
    img_center: tuple[float, float],
    hawor_slam_out: Path,
    max_frames: int | None = None,
    orb_root: Path | None = None,
) -> Path:
    orb_root = orb_root or default_orb_root()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    settings = write_orb_stereo_inertial_yaml(calib_yaml, work_dir / "orb_settings.yaml")
    meta = prepare_tumvi_stereo_imu(
        left_h264, right_h264, cam_timestamps_csv, imu_csv, work_dir / "tumvi", max_frames
    )

    binary = orb_root / "Examples" / "Stereo-Inertial" / "stereo_inertial_tum_vi_headless"
    if not binary.is_file():
        binary = orb_root / "Examples" / "Stereo-Inertial" / "stereo_inertial_tum_vi"
    vocab = orb_root / "Vocabulary" / "ORBvoc.txt"
    if not vocab.is_file():
        raise FileNotFoundError(f"missing vocabulary: {vocab}")
    if not binary.is_file():
        raise FileNotFoundError(f"missing ORB binary: {binary}")

    traj_name = "fyuwor_orb"
    # ORB writes CameraTrajectory.txt / KeyFrameTrajectory when given file_name prefix
    cmd = [
        str(binary),
        str(vocab),
        str(settings),
        meta["cam0"],
        meta["cam1"],
        meta["timestamps"],
        meta["imu"],
        traj_name,
    ]
    env = os.environ.copy()
    env.setdefault("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib:" + env["LD_LIBRARY_PATH"]

    print("+", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(work_dir), env=env)

    # SaveTrajectoryEuRoC writes f_<name>.txt when a trajectory name is provided
    candidates = [
        work_dir / f"f_{traj_name}.txt",
        Path.cwd() / f"f_{traj_name}.txt",
        work_dir / "CameraTrajectory.txt",
        Path.cwd() / "CameraTrajectory.txt",
    ]
    candidates.extend(sorted(work_dir.glob("f_*.txt")))
    euroc = next(
        (
            p
            for p in candidates
            if p.is_file()
            and p.stat().st_size > 0
            and "imu" not in p.name.lower()
            and "timestamps" not in p.name.lower()
        ),
        None,
    )
    if euroc is None:
        raise FileNotFoundError(f"ORB trajectory not found under {work_dir}")

    import numpy as np

    frame_ts = np.load(work_dir / "tumvi" / "frame_timestamps_ns.npy")
    return write_hawor_slam_npz(
        euroc,
        hawor_slam_out,
        frame_ts,
        img_focal=img_focal,
        img_center=img_center,
        settings_yaml=settings,
    )
