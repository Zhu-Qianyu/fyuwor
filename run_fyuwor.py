#!/usr/bin/env python3
"""
fyuwor = HaWoR "full-additions" hands + Scheme C-style camera correction.

Fusion of two independently validated improvements:
  1) Hands from the HaWoR full-additions run (fisheye-calib projection fix +
     temporal MANO smoothing), e.g. test_dataset/output/hawor_fisheye_calib_smooth_500.
  2) Camera trajectory made metric + gravity-aligned:
     - TIME-VARYING metric scale from stereo 3D-3D (Horn/SE3) pair motion
       (fyuwor/scale_horn.py); absorbs the SLAM run's scale drift, which a
       single global scale (original Scheme C) cannot.
     - Gravity alignment from quasi-static IMU accelerometer windows.

Hands are RE-ANCHORED per frame instead of similarity-transformed as a whole:
the (approximately metric) MANO hand-to-camera offset is preserved and glued
onto the corrected camera pose:

    t'_i   : integrated scaled camera centers, then rotated by R_align about t_0
    R'_i   = R_align R_i
    x'_w   = R_align ((x_w - t_i + t^scaled_i) - t_0) + t_0

Outputs (default --out-dir):
  fyuwor_head_state.npz / fyuwor_hand3d.npz / fyuwor_camera_extrinsics.npz
  fyuwor_metrics.json  (+ optional ATE / scale-curve plots)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fyuwor.scheme_c_helpers import (  # noqa: E402
    estimate_gravity_imu,
    load_calib,
    quat_xyzw_to_R,
    R_to_quat_xyzw,
    rotation_align_gravity,
    umeyama,
)
from fyuwor.scale_horn import fit_scale_curve, sample_pair_scales  # noqa: E402

# Optional egodata layout convenience (override with env FYUWOR_EGO or CLI paths).
EGO = Path(os.environ.get("FYUWOR_EGO", str(ROOT.parent)))


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

def integrate_scaled(pos: np.ndarray, scale_curve: np.ndarray) -> np.ndarray:
    """p'_{k+1} = p'_k + s_mid (p_{k+1} - p_k); keeps local shape, fixes scale drift."""
    out = np.zeros_like(pos)
    out[0] = pos[0]
    s_mid = 0.5 * (scale_curve[:-1] + scale_curve[1:])
    steps = np.diff(pos, axis=0) * s_mid[:, None]
    out[1:] = pos[0] + np.cumsum(steps, axis=0)
    return out


def apply_gravity(pos_scaled, ori, R_align):
    p0 = pos_scaled[0]
    pos_new = (R_align @ (pos_scaled - p0).T).T + p0
    ori_new = np.zeros_like(ori)
    for i in range(len(ori)):
        ori_new[i] = R_to_quat_xyzw(R_align @ quat_xyzw_to_R(ori[i]))
    return pos_new, ori_new


def reanchor_hands(hand_pos, cam_old, cam_scaled, R_align):
    """x' = R_align((x - t_i + t_scaled_i) - t_0) + t_0, NaN passthrough."""
    p0 = cam_scaled[0]
    shifted = hand_pos - cam_old[:, None, :] + cam_scaled[:, None, :]
    flat = (shifted - p0).reshape(-1, 3)
    return (R_align @ flat.T).T.reshape(hand_pos.shape) + p0


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def traj_metrics(est, gt):
    res = {}
    for name, with_scale in (("Sim3", True), ("SE3", False)):
        su, R, t = umeyama(est, gt, with_scale=with_scale)
        aligned = (su * (R @ est.T).T) + t
        err = np.linalg.norm(aligned - gt, axis=1)
        de = np.linalg.norm(np.diff(est, axis=0), axis=1)
        dg = np.linalg.norm(np.diff(gt, axis=0), axis=1)
        step_r = float(np.corrcoef(de, dg)[0, 1]) if de.std() > 1e-12 else float("nan")
        res[name] = {
            "umeyama_scale": float(su),
            "rmse_mm": float(np.sqrt((err**2).mean()) * 1000),
            "median_mm": float(np.median(err) * 1000),
            "path_est_m": float(de.sum()),
            "path_gt_m": float(dg.sum()),
            "step_corr": step_r,
        }
    return res


def hand_metrics(est_hand, gt_hand):
    """Joint errors after SE3 alignment fit on pooled valid WRIST correspondences.

    World alignment via the camera trajectory is ill-posed on this clip: the
    camera barely moves (position-only Umeyama leaves the world rotation
    nearly free), and GT head orientation uses a different local convention
    than the HaWoR camera. Wrist correspondences span the workspace and give a
    well-conditioned, convention-free alignment; the residuals then measure
    the consistency of the hand clouds (incl. their metric scale).
    """
    def _valid(pe, ve, pg, vg):
        n = min(len(pe), len(pg))
        pe, ve, pg, vg = pe[:n], ve[:n], pg[:n], vg[:n]
        both = ve & vg & np.isfinite(pe).all(axis=(1, 2)) & np.isfinite(pg).all(axis=(1, 2))
        return pe, ve, pg, both

    sides = {}
    wr_e, wr_g = [], []
    for side in ("left", "right"):
        pe, ve, pg, both = _valid(est_hand[f"{side}_pos"], est_hand[f"{side}_valid"],
                                  gt_hand[f"{side}_pos"], gt_hand[f"{side}_valid"])
        sides[side] = (pe, ve, pg, both)
        wr_e.append(pe[both, 0])
        wr_g.append(pg[both, 0])
    wr_e = np.concatenate(wr_e)
    wr_g = np.concatenate(wr_g)
    if len(wr_e) < 10:
        return {"n_align": int(len(wr_e))}
    s_diag, _, _ = umeyama(wr_e, wr_g, with_scale=True)  # scale reported, not applied
    _, R, t = umeyama(wr_e, wr_g, with_scale=False)

    out = {"n_align": int(len(wr_e)), "hand_cloud_sim3_scale": float(s_diag)}
    for side, (pe, ve, pg, both) in sides.items():
        if both.sum() < 5:
            out[side] = {"n": int(both.sum())}
            continue
        pa = ((R @ pe[both].reshape(-1, 3).T).T + t).reshape(-1, 21, 3)
        err = np.linalg.norm(pa - pg[both], axis=2) * 1000
        wrist_step = np.linalg.norm(np.diff(pe[:, 0, :], axis=0), axis=1) * 1000
        step_ok = ve[1:] & ve[:-1]
        out[side] = {
            "n": int(both.sum()),
            "wrist_median_mm": float(np.median(err[:, 0])),
            "wrist_rmse_mm": float(np.sqrt((err[:, 0] ** 2).mean())),
            "mpjpe_mm": float(err.mean()),
            "wrist_step_median_mm": float(np.median(wrist_step[step_ok])),
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="fyuwor fusion: full-additions hands + corrected camera")
    p.add_argument("--hawor-dir", type=Path,
                   default=EGO / "test_dataset/output/hawor_fisheye_calib_smooth_500",
                   help="HaWoR full-additions output dir (hawor_*.npz)")
    p.add_argument("--prefix", type=str, default="hawor_")
    p.add_argument("--gt-dir", type=Path,
                   default=EGO / "test_dataset/output/418e3f4f_v3_0035_w00")
    p.add_argument("--calib", type=Path,
                   default=EGO / "camera_pose/data/input/calib.yaml")
    p.add_argument("--tumvi", type=Path,
                   default=EGO / "test_dataset/output/fyuwor/work/left_500/tumvi",
                   help="Stereo frames + imu.txt (prepare with fyuwor/prepare_stereo_imu.py)")
    p.add_argument("--out-dir", type=Path, default=EGO / "test_dataset/output/fyuwor")
    p.add_argument("--frame-step", type=int, default=15, help="Pair span for scale sampling")
    p.add_argument("--stride", type=int, default=5, help="Pair start stride")
    p.add_argument("--scale-window", type=float, default=60.0,
                   help="Half-window (frames) of the moving-median scale curve")
    return p.parse_args()


def main():
    args = parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    hs = np.load(args.hawor_dir / f"{args.prefix}head_state.npz")
    pos = np.asarray(hs["pos"], dtype=np.float64)
    ori = np.asarray(hs["ori"], dtype=np.float64)
    ts = np.asarray(hs["timestamps"])
    ext = np.load(args.hawor_dir / f"{args.prefix}camera_extrinsics.npz")["T_cam2world"]
    hand = dict(np.load(args.hawor_dir / f"{args.prefix}hand3d.npz", allow_pickle=True))
    n = len(pos)

    dev = float(np.nanmax(np.abs(ext[:, :3, 3] - pos)))
    if dev > 1e-6:
        print(f"WARNING: head_state pos vs extrinsics t differ by up to {dev:.2e} m")

    calib = load_calib(args.calib)

    print("=== Time-varying stereo scale (Horn 3D-3D) ===")
    samples = sample_pair_scales(args.tumvi, pos, calib,
                                 frame_step=args.frame_step, stride=args.stride)
    print(f"pairs evaluated={samples['n_evaluated']}, valid samples={len(samples['scales'])}, "
          f"frames covered={samples['n_frames_covered']}/{n}")
    curve = fit_scale_curve(samples, n, window=args.scale_window)
    print(f"scale curve: median={np.median(curve):.3f}, "
          f"range [{curve.min():.3f}, {curve.max():.3f}]")

    print("=== IMU gravity ===")
    frame_ts = np.load(args.tumvi / "frame_timestamps_ns.npy").astype(np.float64)
    T_cam_imu = np.asarray(calib["cam_imu"]["cameras"]["cam0"]["T_cam_imu"], dtype=np.float64)
    grav = estimate_gravity_imu(args.tumvi / "imu.txt", frame_ts, T_cam_imu)
    print(f"static IMU samples={grav['n_static']}, |a|={grav['accel_mean_norm']:.3f}")
    R_align = rotation_align_gravity(np.asarray(grav["g_down_cam"]),
                                     quat_xyzw_to_R(ori[0]))

    # --- Apply: scale integration, then gravity rotation; re-anchor hands ---
    pos_scaled = integrate_scaled(pos, curve)
    pos_new, ori_new = apply_gravity(pos_scaled, ori, R_align)
    ext_new = np.zeros_like(ext)
    for i in range(n):
        ext_new[i] = np.eye(4)
        ext_new[i, :3, :3] = R_align @ ext[i, :3, :3]
        ext_new[i, :3, 3] = pos_new[i]
    left_new = reanchor_hands(np.asarray(hand["left_pos"], float), pos, pos_scaled, R_align)
    right_new = reanchor_hands(np.asarray(hand["right_pos"], float), pos, pos_scaled, R_align)

    # --- Save (overwrite fyuwor outputs) ---
    np.savez(out / "fyuwor_head_state.npz", pos=pos_new, ori=ori_new, timestamps=ts,
             scale_curve=curve,
             method=np.asarray("fyuwor_fulladd_hands_horn_scale_imu_gravity"))
    np.savez(out / "fyuwor_camera_extrinsics.npz", T_cam2world=ext_new)
    np.savez(out / "fyuwor_hand3d.npz",
             left_pos=left_new, left_valid=hand["left_valid"],
             right_pos=right_new, right_valid=hand["right_valid"],
             hand_usage=hand["hand_usage"], joint_names=hand["joint_names"])
    print("wrote fyuwor_*.npz ->", out)

    # --- Evaluate vs GT: full-additions raw vs fused ---
    gt_hs = np.load(args.gt_dir / "head_state.npz")
    gt_pos = np.asarray(gt_hs["pos"], dtype=np.float64)
    gt_ori = np.asarray(gt_hs["ori"], dtype=np.float64)
    gt_hand = dict(np.load(args.gt_dir / "hand3d.npz", allow_pickle=True))
    m = min(n, len(gt_pos))

    results = {
        "n_frames": int(m),
        "scale_samples": {
            "centers": samples["centers"].tolist(),
            "scales": samples["scales"].tolist(),
            "curve_median": float(np.median(curve)),
            "curve_min": float(curve.min()),
            "curve_max": float(curve.max()),
        },
        "gravity": grav,
        "traj_fulladd_raw": traj_metrics(pos[:m], gt_pos[:m]),
        "traj_fyuwor": traj_metrics(pos_new[:m], gt_pos[:m]),
        "hands_fulladd_raw": hand_metrics(
            {k: np.asarray(v)[:m] for k, v in hand.items() if k.endswith(("pos", "valid"))},
            {k: np.asarray(v)[:m] for k, v in gt_hand.items() if k.endswith(("pos", "valid"))}),
        "hands_fyuwor": hand_metrics(
            {"left_pos": left_new[:m], "left_valid": np.asarray(hand["left_valid"])[:m],
             "right_pos": right_new[:m], "right_valid": np.asarray(hand["right_valid"])[:m]},
            {k: np.asarray(v)[:m] for k, v in gt_hand.items() if k.endswith(("pos", "valid"))}),
    }
    (out / "fyuwor_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # --- Plots into the visualization hub ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vis = EGO / "visualization" / "traj"
    vis.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for label, est, color in (("full-additions raw (Sim3)", pos[:m], "#767676"),
                              ("fyuwor fused (Sim3)", pos_new[:m], "#0F4D92")):
        su, R, t = umeyama(est, gt_pos[:m], True)
        aligned = (su * (R @ est.T).T) + t
        ax.plot(np.linalg.norm(aligned - gt_pos[:m], axis=1) * 1000, lw=0.9,
                color=color, label=label)
    ax.set_xlabel("Frame")
    ax.set_ylabel("ATE (mm)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(vis / "traj_fyuwor_ate.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.scatter(samples["centers"], samples["scales"], s=8, color="#B64342",
               alpha=0.6, label="pair samples")
    ax.plot(np.arange(n), curve, color="#0F4D92", lw=1.2, label="fitted scale curve")
    ax.set_xlabel("Frame")
    ax.set_ylabel("metric / SLAM scale")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(vis / "traj_fyuwor_scale_curve.png", dpi=200)
    plt.close(fig)
    print("wrote", vis / "traj_fyuwor_ate.png", "and traj_fyuwor_scale_curve.png")

    # --- Compact report ---
    def line(tag, r):
        return (f"{tag:22} Sim3 scale={r['Sim3']['umeyama_scale']:.3f} "
                f"rmse={r['Sim3']['rmse_mm']:.1f}mm | SE3 rmse={r['SE3']['rmse_mm']:.1f}mm "
                f"path={r['Sim3']['path_est_m']:.3f}m (gt {r['Sim3']['path_gt_m']:.3f}m) "
                f"step_r={r['Sim3']['step_corr']:.3f}")

    print()
    print(line("traj full-add raw", results["traj_fulladd_raw"]))
    print(line("traj fyuwor fused", results["traj_fyuwor"]))
    for tag in ("hands_fulladd_raw", "hands_fyuwor"):
        hh = results[tag]
        print(f"{tag:22} hand-cloud Sim3 scale={hh.get('hand_cloud_sim3_scale', float('nan')):.3f}")
        for side in ("left", "right"):
            h = hh.get(side, {})
            if "wrist_median_mm" in h:
                print(f"  {side:5} wrist_med={h['wrist_median_mm']:.1f}mm "
                      f"mpjpe={h['mpjpe_mm']:.1f}mm step_med={h['wrist_step_median_mm']:.2f}mm "
                      f"(n={h['n']})")
    print("\nwrote", out / "fyuwor_metrics.json")


if __name__ == "__main__":
    main()
