#!/usr/bin/env bash
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hawor
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

OUT=/mnt/f/projects_backup/egodata/test_dataset/output/fyuwor
OTHER=/mnt/f/projects_backup/egodata/test_dataset/otherfiles/418e3f4f_v3_0035_w00
FY=/home/m1836/fyuwor
SEQ="$OUT/work/left_200"
WORK="$SEQ/orb_slam3"
ORB="$FY/thirdparty/ORB_SLAM3"
cd "$FY"

python - <<'PY'
import torch, gc
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
PY

# Ensure fps int
sed -i 's/Camera.fps: 30.0/Camera.fps: 30/' "$WORK/orb_settings.yaml"

echo "=== ORB-SLAM3 Stereo-Inertial ==="
cd "$WORK"
"$ORB/Examples/Stereo-Inertial/stereo_inertial_tum_vi_headless" \
  "$ORB/Vocabulary/ORBvoc.txt" \
  "$WORK/orb_settings.yaml" \
  "$WORK/tumvi/mav0/cam0/data" \
  "$WORK/tumvi/mav0/cam1/data" \
  "$WORK/tumvi/timestamps.txt" \
  "$WORK/tumvi/imu.txt" \
  fyuwor_orb
cd "$FY"

echo "=== convert ORB traj -> HaWoR npz ==="
python - <<PY
from pathlib import Path
import numpy as np
from fyuwor.orb_to_hawor_npz import write_hawor_slam_npz
work = Path("$WORK")
seq = Path("$SEQ")
euroc = work / "f_fyuwor_orb.txt"
assert euroc.is_file(), euroc
frame_ts = np.load(work / "tumvi" / "frame_timestamps_ns.npy")
# HaWoR seq may have 200 or 201 frames from extract
import glob
n_img = len(glob.glob(str(seq / "extracted_images" / "*.jpg")))
frame_ts = frame_ts[:n_img]
out = seq / "SLAM" / "hawor_slam_w_scale_0_{}.npz".format(n_img)
write_hawor_slam_npz(
    euroc, out, frame_ts,
    img_focal=688.4532694632645,
    img_center=(974.9960593841661, 602.2502222126864),
    settings_yaml=work / "orb_settings.yaml",
)
print("slam", out)
PY

echo "=== hawor infiller ==="
python - <<PY
import os, sys, glob
from pathlib import Path
import torch, gc
sys.path.insert(0, "$FY")
os.chdir("$FY")
from natsort import natsorted
from scripts.scripts_test_video.hawor_video import hawor_infiller
import joblib

class Args:
    video_path = "$OUT/work/left_200.mp4"
    infiller_weight = str(Path("$FY") / "weights/hawor/checkpoints/infiller.pt")
    checkpoint = str(Path("$FY") / "weights/hawor/checkpoints/hawor.ckpt")
    img_focal = 688.4532694632645
    input_type = "file"

args = Args()
seq = Path("$SEQ")
# discover start/end from tracks folder
tracks = list(seq.glob("tracks_*"))[0]
start_idx, end_idx = map(int, tracks.name.replace("tracks_", "").split("_"))
frame_chunks_all = joblib.load(tracks / "frame_chunks_all.npy")
gc.collect(); torch.cuda.empty_cache()
hawor_infiller(args, start_idx, end_idx, frame_chunks_all)
print("infiller done")
PY

mkdir -p "$OUT/raw"
cp -f "$SEQ/world_space_res.pth" "$OUT/raw/" 2>/dev/null || true
cp -f "$SEQ/mano_21joints_world.json" "$OUT/raw/" 2>/dev/null || true
cp -f "$SEQ"/SLAM/hawor_slam_w_scale_*.npz "$OUT/raw/" 2>/dev/null || true

python /mnt/f/projects_backup/egodata/test_dataset/convert_hawor_to_npz.py \
  --seq-folder "$SEQ" \
  --out-dir "$OUT" \
  --timestamps-csv "$OTHER/cam_timestamps.csv"

cd "$OUT"
for f in hawor_hand3d.npz hawor_head_state.npz hawor_camera_extrinsics.npz; do
  if [ -f "$f" ]; then mv -f "$f" "${f/hawor_/fyuwor_}"; fi
done
echo "=== done ==="
ls -lh "$OUT" "$OUT/raw"
