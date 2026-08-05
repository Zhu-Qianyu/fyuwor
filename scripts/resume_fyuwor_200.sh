#!/usr/bin/env bash
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hawor
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}
# reduce fragmentation
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

OUT=/mnt/f/projects_backup/egodata/test_dataset/output/fyuwor
IN=/mnt/f/projects_backup/egodata/test_dataset/input/418e3f4f_v3_0035_w00
OTHER=/mnt/f/projects_backup/egodata/test_dataset/otherfiles/418e3f4f_v3_0035_w00
FY=/home/m1836/fyuwor
cd "$FY"

# free any leftover GPU state
python - <<'PY'
import torch, gc
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    print('cuda free:', torch.cuda.mem_get_info())
PY

echo "=== resume fyuwor (detect should skip) ==="
python -u run_fyuwor.py \
  --video_path "$OUT/work/left_200.mp4" \
  --right_video "$OUT/work/right_200.mp4" \
  --calib "$IN/calib.yaml" \
  --cam_timestamps "$OTHER/cam_timestamps.csv" \
  --imu "$OTHER/imu.csv" \
  --img_focal 688.4532694632645 \
  --max_frames 200 \
  2>&1 | tee -a "$OUT/run_fyuwor_200.log"

SEQ="$OUT/work/left_200"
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
