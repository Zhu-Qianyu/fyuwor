#!/usr/bin/env bash
# Deploy maskorbslam into the world-ego-annotation camera_pose pipeline tree.
#
# Default destination (override with DEST=...):
#   /home/qian/world-ego-annotation/pipelines/camera_pose/maskorbslam
#
# Run THIS SCRIPT ON THE SERVER (or any host that can write to DEST).
# It does NOT need the rest of the fyuwor repo at runtime — only copies the
# self-contained maskorbslam/ directory + optionally clones ORB-SLAM3 next to it.
#
# Usage:
#   bash maskorbslam/scripts/deploy_to_camera_pose.sh
#   DEST=/other/path bash maskorbslam/scripts/deploy_to_camera_pose.sh
#   SKIP_ORB=1 bash ...          # do not clone ORB-SLAM3
#   BUILD=1 bash ...             # also apply patches and build the binary
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$(dirname "$HERE")"                                   # .../maskorbslam
DEST="${DEST:-/home/qian/world-ego-annotation/pipelines/camera_pose/maskorbslam}"
PARENT="$(dirname "$DEST")"
ORB_DEST="${ORB_DEST:-$PARENT/ORB_SLAM3}"
SKIP_ORB="${SKIP_ORB:-0}"
BUILD="${BUILD:-0}"

echo "== source : $SRC"
echo "== dest   : $DEST"
echo "== orb    : $ORB_DEST  (SKIP_ORB=$SKIP_ORB BUILD=$BUILD)"

if [ ! -f "$SRC/README.md" ] || [ ! -d "$SRC/patches" ]; then
  echo "ERROR: $SRC does not look like the maskorbslam tree" >&2
  exit 1
fi

mkdir -p "$PARENT"
rsync -a --delete \
  --exclude '__pycache__/' --exclude '*.pyc' --exclude '.git/' \
  "$SRC/" "$DEST/"

# Convenience symlink so camera_pose/README can find docs as ./maskorbslam
echo "== synced maskorbslam -> $DEST"

if [ "$SKIP_ORB" != "1" ]; then
  if [ -d "$ORB_DEST/.git" ]; then
    echo "== ORB-SLAM3 already present at $ORB_DEST, pulling"
    git -C "$ORB_DEST" fetch --depth 1 origin 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4 || true
    git -C "$ORB_DEST" checkout 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4 || true
  else
    echo "== cloning ORB-SLAM3 into $ORB_DEST"
    git clone --depth 1 https://github.com/UZ-SLAMLab/ORB_SLAM3.git "$ORB_DEST"
    # Prefer the commit the patch was authored against when available.
    git -C "$ORB_DEST" fetch --depth 1 origin 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4 || true
    git -C "$ORB_DEST" checkout 4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4 || true
  fi
fi

if [ "$BUILD" = "1" ]; then
  if [ ! -d "$ORB_DEST" ]; then
    echo "ERROR: BUILD=1 but ORB-SLAM3 missing at $ORB_DEST" >&2
    exit 1
  fi
  echo "== applying patches + building"
  bash "$DEST/scripts/apply_patches.sh" "$ORB_DEST"
  # Thirdparty + vocab (first time)
  if [ ! -f "$ORB_DEST/Thirdparty/DBoW2/lib/libDBoW2.so" ]; then
    (cd "$ORB_DEST" && bash build.sh) || {
      echo "WARN: official build.sh failed; falling back to manual thirdparty build"
      export CC="${CC:-gcc}" CXX="${CXX:-g++}"
      for d in DBoW2 g2o; do
        cmake -S "$ORB_DEST/Thirdparty/$d" -B "$ORB_DEST/Thirdparty/$d/build" -DCMAKE_BUILD_TYPE=Release
        cmake --build "$ORB_DEST/Thirdparty/$d/build" -j"$(nproc)"
      done
      cmake -S "$ORB_DEST/Thirdparty/Sophus" -B "$ORB_DEST/Thirdparty/Sophus/build" \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF \
        -DCMAKE_CXX_FLAGS="-Wno-error=array-bounds -Wno-array-bounds"
      cmake --build "$ORB_DEST/Thirdparty/Sophus/build" -j"$(nproc)"
    }
  fi
  if [ -f "$ORB_DEST/Vocabulary/ORBvoc.txt.tar.gz" ] && [ ! -f "$ORB_DEST/Vocabulary/ORBvoc.txt" ]; then
    tar -xf "$ORB_DEST/Vocabulary/ORBvoc.txt.tar.gz" -C "$ORB_DEST/Vocabulary"
  fi
  export CC="${CC:-gcc}" CXX="${CXX:-g++}"
  cmake -S "$ORB_DEST" -B "$ORB_DEST/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$ORB_DEST/build" -j"$(nproc)" --target stereo_inertial_tum_vi_masked
  bash "$DEST/tests/run_test.sh" "$ORB_DEST"
fi

cat <<EOF

DEPLOY_OK
  maskorbslam : $DEST
  ORB-SLAM3   : $ORB_DEST
  binary      : $ORB_DEST/Examples/Stereo-Inertial/stereo_inertial_tum_vi_masked

Next:
  cd $DEST
  python gen_hand_masks.py --images <tumvi>/mav0/cam0/data --out <work>/masks/cam0 \\
      --detector <path>/detector.pt
  python run_maskorbslam.py --tumvi <tumvi> --settings <orb.yaml> --detector <path>/detector.pt \\
      --orb-root $ORB_DEST --work-dir <work>
EOF
