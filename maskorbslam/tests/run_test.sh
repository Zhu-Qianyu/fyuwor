#!/usr/bin/env bash
# Build and run the ORBextractor mask-filtering functional test against a
# patched + built ORB-SLAM3 checkout (lib/libORB_SLAM3.so must exist).
# Usage: bash run_test.sh [ORB_SLAM3_DIR]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORB="${1:-$(dirname "$(dirname "$HERE")")/thirdparty/ORB_SLAM3}"

if [ ! -f "$ORB/lib/libORB_SLAM3.so" ]; then
  echo "ERROR: $ORB/lib/libORB_SLAM3.so not found (build ORB-SLAM3 first)" >&2
  exit 1
fi

BIN="$(mktemp -u /tmp/maskorbslam_test_XXXX)"
g++ -std=c++14 -O2 "$HERE/test_mask.cc" \
  -I"$ORB/include" -I"$ORB" -I"$ORB/Thirdparty/Sophus" -I/usr/include/eigen3 \
  $(pkg-config --cflags opencv4) \
  -L"$ORB/lib" -lORB_SLAM3 $(pkg-config --libs opencv4) \
  -Wl,-rpath,"$ORB/lib" -o "$BIN"
"$BIN"
