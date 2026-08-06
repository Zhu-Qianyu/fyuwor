"""Geometry, stereo, and IMU-gravity helpers used by fyuwor.

Vendored/adapted from egodata/camera_pose Scheme C so this package is
self-contained for GitHub (no hard dependency on a sibling camera_pose tree).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml


def quat_xyzw_to_R(q: np.ndarray) -> np.ndarray:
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


def R_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64)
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
    return q / np.linalg.norm(q)


def umeyama(X: np.ndarray, Y: np.ndarray, with_scale: bool = True):
    mu_x, mu_y = X.mean(0), Y.mean(0)
    Xc, Yc = X - mu_x, Y - mu_y
    cov = (Yc.T @ Xc) / len(X)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    var_x = (Xc**2).sum() / len(X)
    s = float((S * np.diag(D)).sum() / var_x) if with_scale else 1.0
    t = mu_y - s * R @ mu_x
    return s, R, t


def load_calib(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_stereo_maps(calib: dict, baseline_sign: float = 1.0):
    """Return rectify maps for fisheye stereo. baseline_sign +1=dataset T, -1=inv(T)."""
    K1 = np.ascontiguousarray(calib["left"]["K"], dtype=np.float64)
    K2 = np.ascontiguousarray(calib["right"]["K"], dtype=np.float64)
    D1 = np.ascontiguousarray(calib["left"]["D"], dtype=np.float64).reshape(4, 1)
    D2 = np.ascontiguousarray(calib["right"]["D"], dtype=np.float64).reshape(4, 1)
    R = np.ascontiguousarray(calib["stereo"]["R_left_to_right"], dtype=np.float64)
    T = np.ascontiguousarray(calib["stereo"]["T_left_to_right"], dtype=np.float64).reshape(3, 1)
    if baseline_sign < 0:
        T4 = np.eye(4)
        T4[:3, :3] = R
        T4[:3, 3] = T.ravel()
        T_inv = np.linalg.inv(T4)
        R = np.ascontiguousarray(T_inv[:3, :3])
        T_c1c2 = np.ascontiguousarray(T_inv[:3, 3:].reshape(3, 1))
    else:
        T_c1c2 = T.copy()

    w, h = calib["left"]["image_size"]
    R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(
        K1, D1, K2, D2, (w, h), R, T_c1c2,
        flags=cv2.fisheye.CALIB_ZERO_DISPARITY, balance=0.0, fov_scale=1.0,
    )
    map1x, map1y = cv2.fisheye.initUndistortRectifyMap(K1, D1, R1, P1, (w, h), cv2.CV_32FC1)
    map2x, map2y = cv2.fisheye.initUndistortRectifyMap(K2, D2, R2, P2, (w, h), cv2.CV_32FC1)
    return {
        "map1": (map1x, map1y),
        "map2": (map2x, map2y),
        "P1": np.ascontiguousarray(P1),
        "P2": np.ascontiguousarray(P2),
        "Q": Q,
        "R1": R1,
        "size": (w, h),
        "T_c1c2": T_c1c2.ravel().copy(),
    }


def list_stereo_frames(tumvi: Path) -> list[tuple[Path, Path, int]]:
    cam0 = sorted((Path(tumvi) / "mav0" / "cam0" / "data").glob("*.png"))
    cam1_dir = Path(tumvi) / "mav0" / "cam1" / "data"
    pairs = []
    for p0 in cam0:
        p1 = cam1_dir / p0.name
        if p1.is_file():
            pairs.append((p0, p1, int(p0.stem)))
    return pairs


def rectify_pair(p0: Path, p1: Path, maps: dict):
    img0 = cv2.imread(str(p0), cv2.IMREAD_GRAYSCALE)
    img1 = cv2.imread(str(p1), cv2.IMREAD_GRAYSCALE)
    r0 = cv2.remap(img0, maps["map1"][0], maps["map1"][1], cv2.INTER_LINEAR)
    r1 = cv2.remap(img1, maps["map2"][0], maps["map2"][1], cv2.INTER_LINEAR)
    return r0, r1


def stereo_match_points(r0, r1, max_points: int = 800):
    corners = cv2.goodFeaturesToTrack(
        r0, maxCorners=max_points, qualityLevel=0.01, minDistance=12, blockSize=7
    )
    if corners is None or len(corners) < 30:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    pts0 = corners.reshape(-1, 2).astype(np.float32)
    pts1, st, _ = cv2.calcOpticalFlowPyrLK(
        r0, r1, pts0.reshape(-1, 1, 2), None, winSize=(31, 7), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    st = st.reshape(-1).astype(bool)
    pts0, pts1 = pts0[st], pts1.reshape(-1, 2)[st]
    ok = np.abs(pts0[:, 1] - pts1[:, 1]) < 2.0
    pts0, pts1 = pts0[ok], pts1[ok]
    disp = pts0[:, 0] - pts1[:, 0]
    ok = np.abs(disp) > 0.5
    pts0, pts1, disp = pts0[ok], pts1[ok], disp[ok]
    if len(pts0) < 20:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    return pts0, pts1, disp


def triangulate(pts0: np.ndarray, pts1: np.ndarray, P1, P2) -> np.ndarray:
    hom = cv2.triangulatePoints(P1, P2, pts0.T.astype(np.float64), pts1.T.astype(np.float64))
    return (hom[:3] / hom[3]).T


def stereo_sparse_3d(r0, r1, P1, P2):
    pts0, pts1, disp = stereo_match_points(r0, r1)
    if len(pts0) < 20:
        return np.zeros((0, 2)), np.zeros((0, 3))
    if np.median(disp) < 0:
        X = triangulate(pts1, pts0, P2, P1)
    else:
        X = triangulate(pts0, pts1, P1, P2)
    ok = (X[:, 2] > 0.15) & (X[:, 2] < 4.0) & np.isfinite(X).all(axis=1)
    return pts0[ok], X[ok]


def match_temporal(r_a, pts_a, r_b):
    if len(pts_a) == 0:
        return pts_a, pts_a, np.zeros(0, dtype=bool)
    pb, st, err = cv2.calcOpticalFlowPyrLK(
        r_a, r_b, pts_a.reshape(-1, 1, 2), None, winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    st = st.reshape(-1).astype(bool)
    err = err.reshape(-1)
    st &= err < 20
    pa2, st2, _ = cv2.calcOpticalFlowPyrLK(
        r_b, r_a, pb.reshape(-1, 1, 2), None, winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    st2 = st2.reshape(-1).astype(bool)
    fb = np.linalg.norm(pts_a - pa2.reshape(-1, 2), axis=1)
    st &= st2 & (fb < 1.0)
    return pts_a[st], pb.reshape(-1, 2)[st], st


def estimate_gravity_imu(imu_txt: Path, frame_ts_ns: np.ndarray, T_cam_imu: np.ndarray, g_mag: float = 9.81) -> dict:
    imu = np.loadtxt(str(imu_txt), delimiter=",", comments="#")
    t = imu[:, 0]
    gyro = imu[:, 1:4]
    accel = imu[:, 4:7]
    t0, t1 = float(frame_ts_ns[0]), float(frame_ts_ns[-1])
    if np.nanmedian(t) < 1e12:
        t = t * 1e9
    m = (t >= t0) & (t <= t1)
    gyro, accel, t = gyro[m], accel[m], t[m]
    g_norm = np.linalg.norm(accel, axis=1)
    w_norm = np.linalg.norm(gyro, axis=1)
    static = (w_norm < 0.08) & (np.abs(g_norm - g_mag) < 0.6)
    if static.sum() < 50:
        static = (w_norm < 0.15) & (np.abs(g_norm - g_mag) < 1.0)
    if static.sum() < 20:
        raise RuntimeError(f"too few static IMU samples: {static.sum()}")
    a_mean = accel[static].mean(0)
    g_down_imu = -a_mean / np.linalg.norm(a_mean)
    g_down_cam = T_cam_imu[:3, :3] @ g_down_imu
    g_down_cam = g_down_cam / np.linalg.norm(g_down_cam)
    return {
        "g_down_imu": g_down_imu.tolist(),
        "g_down_cam": g_down_cam.tolist(),
        "n_static": int(static.sum()),
        "accel_mean_norm": float(np.linalg.norm(a_mean)),
    }


def rotation_align_gravity(g_down_cam: np.ndarray, R_wc0: np.ndarray) -> np.ndarray:
    g_w = R_wc0 @ g_down_cam
    g_w = g_w / np.linalg.norm(g_w)
    target = np.array([0.0, 0.0, -1.0])
    v = np.cross(g_w, target)
    c = float(np.dot(g_w, target))
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
