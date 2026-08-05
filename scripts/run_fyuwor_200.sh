#!/usr/bin/env bash
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hawor
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}

OUT=/mnt/f/projects_backup/egodata/test_dataset/output/fyuwor
IN=/mnt/f/projects_backup/egodata/test_dataset/input/418e3f4f_v3_0035_w00
OTHER=/mnt/f/projects_backup/egodata/test_dataset/otherfiles/418e3f4f_v3_0035_w00
FY=/home/m1836/fyuwor

mkdir -p "$OUT/work" "$OUT/raw"
cd "$FY"

echo "=== prepare 200-frame videos ==="
ffmpeg -y -framerate 30 -i "$IN/left.h264" -frames:v 200 -c:v libx264 -crf 18 -pix_fmt yuv420p "$OUT/work/left_200.mp4"
ffmpeg -y -framerate 30 -i "$IN/right.h264" -frames:v 200 -c:v libx264 -crf 18 -pix_fmt yuv420p "$OUT/work/right_200.mp4"
ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$OUT/work/left_200.mp4"

echo "=== run fyuwor pipeline ==="
python -u run_fyuwor.py \
  --video_path "$OUT/work/left_200.mp4" \
  --right_video "$OUT/work/right_200.mp4" \
  --calib "$IN/calib.yaml" \
  --cam_timestamps "$OTHER/cam_timestamps.csv" \
  --imu "$OTHER/imu.csv" \
  --img_focal 688.4532694632645 \
  --max_frames 200 \
  2>&1 | tee "$OUT/run_fyuwor_200.log"

SEQ="$OUT/work/left_200"
echo "=== collect outputs from $SEQ ==="
mkdir -p "$OUT/raw"
if [ -d "$SEQ" ]; then
  cp -f "$SEQ/world_space_res.pth" "$OUT/raw/" 2>/dev/null || true
  cp -f "$SEQ/mano_21joints_world.json" "$OUT/raw/" 2>/dev/null || true
  cp -f "$SEQ"/SLAM/hawor_slam_w_scale_*.npz "$OUT/raw/" 2>/dev/null || true
fi

echo "=== convert to dataset npz ==="
python /mnt/f/projects_backup/egodata/test_dataset/convert_hawor_to_npz.py \
  --seq-folder "$SEQ" \
  --out-dir "$OUT" \
  --timestamps-csv "$OTHER/cam_timestamps.csv"

# rename hawor_* to fyuwor_* for clarity
cd "$OUT"
for f in hawor_hand3d.npz hawor_head_state.npz hawor_camera_extrinsics.npz; do
  if [ -f "$f" ]; then
    mv -f "$f" "${f/hawor_/fyuwor_}"
  fi
done

echo "=== done ==="
ls -lh "$OUT" "$OUT/raw" || true
