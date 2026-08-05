#!/usr/bin/env bash
set -euo pipefail
FY=/home/m1836/fyuwor
HW=/home/m1836/HaWoR
mkdir -p "$FY"/{fyuwor,weights,data,configs,outputs}

for d in hawor lib infiller scripts _DATA; do
  mkdir -p "$FY/$d"
  rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' "$HW/$d/" "$FY/$d/"
done

cp "$HW/requirements.txt" "$FY/requirements.txt"
cp "$HW/demo.py" "$FY/hawor_demo_reference.py"

mkdir -p "$FY/weights/hawor/checkpoints" "$FY/weights/external"
# Prefer hardlink for multi-GB weights; fall back to symlink
link_or_sym() {
  local src=$1 dst=$2
  if [ -e "$dst" ]; then return 0; fi
  ln "$src" "$dst" 2>/dev/null || ln -s "$src" "$dst"
}
link_or_sym "$HW/weights/hawor/checkpoints/hawor.ckpt" "$FY/weights/hawor/checkpoints/hawor.ckpt"
link_or_sym "$HW/weights/hawor/checkpoints/infiller.pt" "$FY/weights/hawor/checkpoints/infiller.pt"

# Copy remaining hawor weight metadata (yaml etc.) without re-copying huge ckpts
rsync -a --exclude 'checkpoints/*.ckpt' --exclude 'checkpoints/*.pt' \
  "$HW/weights/hawor/" "$FY/weights/hawor/"

if [ -f "$HW/weights/external/droid.pth" ]; then
  link_or_sym "$HW/weights/external/droid.pth" "$FY/weights/external/droid.pth"
fi

# detector used by detect/track
DET=$(find "$HW" -name 'detector.pt' 2>/dev/null | head -1 || true)
if [ -n "$DET" ]; then
  mkdir -p "$FY/_DATA"
  link_or_sym "$DET" "$FY/_DATA/detector.pt"
  echo "detector: $DET"
fi

# Remove copied DROID/Metric3D-only slam script dependency note: keep hawor_slam.py
# but fyuwor will not call it.

echo "=== layout ==="
ls -la "$FY"
ls -la "$FY/weights/hawor/checkpoints/"
du -sh "$FY" "$FY/hawor" "$FY/lib" "$FY/infiller" "$FY/scripts" "$FY/_DATA" "$FY/thirdparty" 2>/dev/null || true
echo COPY_DONE
