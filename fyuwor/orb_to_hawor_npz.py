"""Convert ORB-SLAM3 EuRoC/TUM trajectory into HaWoR SLAM npz format."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_euroc_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    EuRoC / ORB-SLAM3 SaveTrajectoryEuRoC format:
      timestamp tx ty tz qx qy qz qw
    For Stereo-Inertial this is body/IMU pose Twb (not camera).
    Returns timestamps and traj (N,7) xyz+xyzw.
    """
    stamps, poses = [], []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 8:
                continue
            vals = [float(x) for x in parts[:8]]
            stamps.append(vals[0])
            poses.append(vals[1:8])  # tx ty tz qx qy qz qw
    if not poses:
        raise RuntimeError(f"empty trajectory: {path}")
    return np.asarray(stamps, dtype=np.float64), np.asarray(poses, dtype=np.float32)


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n if n > 0 else 0.0
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    m = R
    t = np.trace(m)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        w = 0.25 / s
        x = (m[2, 1] - m[1, 2]) * s
        y = (m[0, 2] - m[2, 0]) * s
        z = (m[1, 0] - m[0, 1]) * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return (q / np.linalg.norm(q)).astype(np.float32)


def pose7_to_T(pose: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_matrix(pose[3:7])
    T[:3, 3] = pose[:3]
    return T


def T_to_pose7(T: np.ndarray) -> np.ndarray:
    return np.concatenate([T[:3, 3].astype(np.float32), matrix_to_quat_xyzw(T[:3, :3])])


def body_traj_to_camera_traj(traj_body: np.ndarray, T_b_c1: np.ndarray) -> np.ndarray:
    """
    ORB-SLAM3 Stereo-Inertial EuRoC traj is Twb (IMU body → world).
    HaWoR needs Twc (left camera → world).

    ORB yaml IMU.T_b_c1 maps points body → left camera (p_c = T_b_c1 p_b),
    therefore Twc = Twb @ inv(T_b_c1).
    """
    T_c_b = np.linalg.inv(np.asarray(T_b_c1, dtype=np.float64))
    out = np.zeros_like(traj_body)
    for i, pose in enumerate(traj_body):
        Twb = pose7_to_T(pose)
        Twc = Twb @ T_c_b
        out[i] = T_to_pose7(Twc)
    return out


def load_T_b_c1_from_orb_yaml(settings_yaml: Path) -> np.ndarray:
    """Parse OpenCV-matrix IMU.T_b_c1 from an ORB settings YAML."""
    lines = settings_yaml.read_text(encoding="utf-8").splitlines()
    data: list[float] = []
    capture = False
    for line in lines:
        if line.startswith("IMU.T_b_c1:"):
            capture = True
            continue
        if capture and "data:" in line:
            raw = line.split("data:", 1)[1].strip().lstrip("[").rstrip("]")
            data = [float(x) for x in raw.split(",") if x.strip()]
            break
    if len(data) != 16:
        raise RuntimeError(f"failed to parse IMU.T_b_c1 from {settings_yaml}")
    return np.asarray(data, dtype=np.float64).reshape(4, 4)


def _match_traj_to_frames(
    traj_stamps: np.ndarray,
    traj: np.ndarray,
    frame_stamps_ns: np.ndarray,
) -> np.ndarray:
    """Nearest-neighbor assign ORB poses to each HaWoR/video frame timestamp."""
    med = float(np.median(traj_stamps))
    if med > 1e12:
        traj_ns = traj_stamps
    else:
        traj_ns = traj_stamps * 1e9

    out = np.zeros((len(frame_stamps_ns), 7), dtype=np.float32)
    for i, t in enumerate(frame_stamps_ns):
        j = int(np.argmin(np.abs(traj_ns - t)))
        out[i] = traj[j]
    return out


def write_hawor_slam_npz(
    euroc_traj_path: Path,
    out_npz: Path,
    frame_timestamps_ns: np.ndarray,
    img_focal: float,
    img_center: tuple[float, float],
    T_b_c1: np.ndarray | None = None,
    settings_yaml: Path | None = None,
) -> Path:
    """
    Write HaWoR-compatible SLAM file:
      traj (N,7) float32: x y z qx qy qz qw  (left-camera-to-world, metres)
      scale: 1.0
    """
    stamps, traj_body = load_euroc_trajectory(euroc_traj_path)
    if T_b_c1 is None:
        if settings_yaml is None:
            raise ValueError("need T_b_c1 or settings_yaml to convert body→camera")
        T_b_c1 = load_T_b_c1_from_orb_yaml(settings_yaml)
    traj_cam = body_traj_to_camera_traj(traj_body, T_b_c1)
    aligned = _match_traj_to_frames(stamps, traj_cam, np.asarray(frame_timestamps_ns, dtype=np.int64))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        tstamp=np.array([0, len(aligned)], dtype=np.int32),
        disps=np.zeros((1, 1, 1), dtype=np.float32),
        traj=aligned,
        img_focal=np.float64(img_focal),
        img_center=np.asarray(img_center, dtype=np.float64),
        scale=np.float64(1.0),
        source=np.asarray("orb_slam3_stereo_inertial"),
    )
    print(f"Wrote HaWoR SLAM npz ({len(aligned)} frames, scale=1.0, body→cam) -> {out_npz}")
    return out_npz
