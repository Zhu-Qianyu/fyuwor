#!/usr/bin/env bash
set -euo pipefail
echo "=== fyuwor ==="
ls /home/m1836/fyuwor
ls /home/m1836/fyuwor/fyuwor
ls -lh /home/m1836/fyuwor/thirdparty/ORB_SLAM3/Examples/Stereo-Inertial/stereo_inertial_tum_vi_headless
test -f /home/m1836/fyuwor/scripts/scripts_test_video/hawor_video.py && echo hawor_video_ok
test -f /home/m1836/fyuwor/weights/hawor/checkpoints/hawor.ckpt && echo weights_ok
test -f /home/m1836/fyuwor/weights/external/detector.pt && echo detector_ok

python3 <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "/home/m1836/fyuwor")
from fyuwor.calib_to_orb_yaml import write_orb_stereo_inertial_yaml
p = write_orb_stereo_inertial_yaml(
    Path("/mnt/f/projects_backup/egodata/test_dataset/input/418e3f4f_v3_0035_w00/calib.yaml"),
    Path("/home/m1836/fyuwor/configs/orb_settings_test.yaml"),
)
print("yaml", p, p.stat().st_size)
PY

echo "=== original HaWoR ==="
ls /home/m1836/HaWoR/demo.py /home/m1836/HaWoR/scripts/scripts_test_video/hawor_slam.py
test ! -d /home/m1836/HaWoR/fyuwor && echo no_fyuwor_in_original
test ! -d /home/m1836/HaWoR/thirdparty/ORB_SLAM3 && echo no_orb_in_original
echo VERIFY_OK
