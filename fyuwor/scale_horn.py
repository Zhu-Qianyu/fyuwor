"""Time-varying metric scale from stereo 3D-3D (Horn/SE3) pair motion.

Scheme C's original estimator projects the stereo point-motion residual onto
the SLAM translation direction; that is biased when the trajectory direction
or relative rotation is noisy (observed on the HaWoR full-additions run).
Here we instead fit a full SE3 between the metric stereo point clouds of two
frames and use only the translation NORM, which is trajectory-independent.
Per-pair scale samples s_k = |t_stereo| / |t_slam| are then combined into a
smooth per-frame scale curve to also absorb slow SLAM scale drift.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from fyuwor.scheme_c_helpers import (
    build_stereo_maps,
    list_stereo_frames,
    match_temporal,
    rectify_pair,
    stereo_sparse_3d,
    triangulate,
    umeyama,
)


def stereo_pair_motion(pairs, i: int, j: int, maps) -> tuple[float, int] | None:
    """Robust SE3 fit X_j = R X_i + t on stereo correspondences; returns (|t| m, inliers)."""
    P1, P2 = maps["P1"], maps["P2"]
    r0_i, r1_i = rectify_pair(pairs[i][0], pairs[i][1], maps)
    r0_j, r1_j = rectify_pair(pairs[j][0], pairs[j][1], maps)
    pts0_i, X_i = stereo_sparse_3d(r0_i, r1_i, P1, P2)
    if len(X_i) < 40:
        return None
    pts_a, pts_b, _ = match_temporal(r0_i, pts0_i.astype(np.float32), r0_j)
    if len(pts_a) < 30:
        return None
    pts1_b, st, _ = cv2.calcOpticalFlowPyrLK(
        r0_j, r1_j, pts_b.reshape(-1, 1, 2), None, winSize=(31, 7), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    st = st.reshape(-1).astype(bool)
    pts1_b = pts1_b.reshape(-1, 2)
    disp_j = pts_b[:, 0] - pts1_b[:, 0]
    st &= (np.abs(pts_b[:, 1] - pts1_b[:, 1]) < 2.0) & (np.abs(disp_j) > 0.5)
    if st.sum() < 25:
        return None
    idx = np.array([int(np.argmin(np.linalg.norm(pts0_i - p, axis=1))) for p in pts_a])[st]
    X_i_m = X_i[idx]
    pb, p1b = pts_b[st], pts1_b[st]
    if np.median(pb[:, 0] - p1b[:, 0]) < 0:
        X_j = triangulate(p1b, pb, P2, P1)
    else:
        X_j = triangulate(pb, p1b, P1, P2)
    ok = (X_j[:, 2] > 0.15) & (X_j[:, 2] < 4.0) & (X_i_m[:, 2] > 0.15) & (X_i_m[:, 2] < 4.0)
    X_i_m, X_j = X_i_m[ok], X_j[ok]
    if len(X_i_m) < 20:
        return None
    keep = np.ones(len(X_i_m), bool)
    for _ in range(3):
        _, R, t = umeyama(X_i_m[keep], X_j[keep], with_scale=False)
        res = np.linalg.norm((R @ X_i_m.T).T + t - X_j, axis=1)
        med = np.median(res[keep])
        mad = np.median(np.abs(res[keep] - med)) + 1e-9
        new = res < med + 3 * 1.4826 * mad
        if new.sum() < 15 or new.sum() == keep.sum():
            keep = new if new.sum() >= 15 else keep
            break
        keep = new
    _, R, t = umeyama(X_i_m[keep], X_j[keep], with_scale=False)
    return float(np.linalg.norm(t)), int(keep.sum())


def sample_pair_scales(
    tumvi: Path,
    slam_pos: np.ndarray,
    calib: dict,
    frame_step: int = 15,
    stride: int = 5,
    min_stereo_m: float = 0.004,
    min_slam_m: float = 0.002,
) -> dict:
    """Scale samples s = |t_stereo| / |t_slam| at pair-center frames."""
    maps = build_stereo_maps(calib, baseline_sign=1.0)
    pairs = list_stereo_frames(tumvi)
    n = min(len(pairs), len(slam_pos))
    centers, scales, weights = [], [], []
    n_eval = 0
    for i in range(0, n - frame_step, stride):
        j = i + frame_step
        t_slam = float(np.linalg.norm(slam_pos[j] - slam_pos[i]))
        if t_slam < min_slam_m:
            continue
        r = stereo_pair_motion(pairs, i, j, maps)
        n_eval += 1
        if r is None:
            continue
        t_st, n_in = r
        if t_st < min_stereo_m:
            continue
        centers.append(0.5 * (i + j))
        scales.append(t_st / t_slam)
        weights.append(n_in)
    return {
        "centers": np.asarray(centers, float),
        "scales": np.asarray(scales, float),
        "weights": np.asarray(weights, float),
        "n_evaluated": n_eval,
        "n_frames_covered": n,
    }


def fit_scale_curve(samples: dict, n_frames: int, window: float = 60.0) -> np.ndarray:
    """Per-frame scale via moving robust (median) fit over pair samples."""
    c, s = samples["centers"], samples["scales"]
    if len(s) == 0:
        raise RuntimeError("no stereo scale samples")
    global_med = float(np.median(s))
    curve = np.full(n_frames, global_med, float)
    for f in range(n_frames):
        m = np.abs(c - f) <= window
        if m.sum() >= 3:
            curve[f] = float(np.median(s[m]))
    # light smoothing to avoid steps in the integrated trajectory
    k = 15
    kern = np.ones(k) / k
    pad = np.pad(curve, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, kern, mode="valid")[:n_frames]
