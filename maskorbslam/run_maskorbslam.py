#!/usr/bin/env python3
"""End-to-end maskorbslam runner.

Input: a TUM-VI-layout folder (mav0/cam0/data, mav0/cam1/data,
timestamps.txt, imu.txt — e.g. produced by fyuwor.prepare_stereo_imu), an
ORB-SLAM3 stereo-inertial settings yaml and the YOLO hand detector weights.

Steps:
  1) generate hand masks for both cameras (gen_hand_masks.py),
  2) run the patched stereo_inertial_tum_vi_masked binary,
  3) leave f_<name>.txt / kf_<name>.txt EuRoC trajectories in --work-dir.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd))
    subprocess.check_call([str(c) for c in cmd], cwd=str(cwd) if cwd else None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tumvi", type=Path, required=True, help="TUM-VI layout folder")
    ap.add_argument("--settings", type=Path, required=True, help="ORB-SLAM3 stereo-inertial yaml")
    ap.add_argument("--detector", type=Path, required=True, help="YOLO hand detector weights (detector.pt)")
    ap.add_argument("--orb-root", type=Path, default=HERE.parent / "thirdparty" / "ORB_SLAM3")
    ap.add_argument("--work-dir", type=Path, default=None, help="Defaults to <tumvi>/../maskorbslam")
    ap.add_argument("--mano-masks", type=Path, default=None,
                    help="Optional HaWoR model_masks.npy for cam0 (left)")
    ap.add_argument("--traj-name", type=str, default="maskorb")
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--dilate", type=int, default=15)
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--skip-masks", action="store_true", help="Reuse existing masks in work dir")
    args = ap.parse_args()

    cam0 = args.tumvi / "mav0" / "cam0" / "data"
    cam1 = args.tumvi / "mav0" / "cam1" / "data"
    times = args.tumvi / "timestamps.txt"
    imu = args.tumvi / "imu.txt"
    for p in (cam0, cam1, times, imu):
        if not p.exists():
            raise SystemExit(f"missing TUM-VI input: {p}")

    work = args.work_dir or (args.tumvi.parent / "maskorbslam")
    mask0 = work / "masks" / "cam0"
    mask1 = work / "masks" / "cam1"
    work.mkdir(parents=True, exist_ok=True)

    binary = args.orb_root / "Examples" / "Stereo-Inertial" / "stereo_inertial_tum_vi_masked"
    vocab = args.orb_root / "Vocabulary" / "ORBvoc.txt"
    if not binary.is_file():
        raise SystemExit(f"missing masked binary: {binary}\n"
                         "Run maskorbslam/scripts/apply_patches.sh and build first.")
    if not vocab.is_file():
        raise SystemExit(f"missing vocabulary: {vocab} (extract ORBvoc.txt.tar.gz)")

    gen = [sys.executable, HERE / "gen_hand_masks.py",
           "--detector", args.detector, "--conf", args.conf,
           "--pad", args.pad, "--dilate", args.dilate]
    if args.max_frames is not None:
        gen += ["--max-frames", args.max_frames]

    if not (args.skip_masks and mask0.is_dir()):
        cmd0 = gen + ["--images", cam0, "--out", mask0]
        if args.mano_masks is not None:
            cmd0 += ["--mano-masks", args.mano_masks]
        run(cmd0)
    if not (args.skip_masks and mask1.is_dir()):
        run(gen + ["--images", cam1, "--out", mask1])

    env = os.environ.copy()
    run([binary, vocab, args.settings, cam0, cam1, times, imu, mask0, mask1, args.traj_name],
        cwd=work)

    traj = work / f"f_{args.traj_name}.txt"
    print(f"\nDone. Trajectory: {traj}" if traj.is_file() else "\nWARNING: trajectory file not found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
