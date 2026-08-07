#!/usr/bin/env bash
# Apply the maskorbslam hand-mask patch to an ORB-SLAM3 checkout and install
# the masked stereo-inertial TUM-VI example (headless) with a CMake target.
#
# Usage: bash apply_patches.sh [ORB_SLAM3_DIR]
#   ORB_SLAM3_DIR defaults to <repo>/thirdparty/ORB_SLAM3
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MASKORB="$(dirname "$HERE")"
ORB="${1:-$(dirname "$MASKORB")/thirdparty/ORB_SLAM3}"

if [ ! -f "$ORB/CMakeLists.txt" ]; then
  echo "ERROR: ORB-SLAM3 not found at $ORB (run: git submodule update --init thirdparty/ORB_SLAM3)" >&2
  exit 1
fi

echo "== ORB-SLAM3: $ORB"

# 1) Core patch (idempotent: skip if already applied)
if grep -q "SetStereoMasks" "$ORB/include/System.h" 2>/dev/null; then
  echo "== core patch already applied, skipping"
else
  git -C "$ORB" apply --check "$MASKORB/patches/orbslam3_hand_mask.patch"
  git -C "$ORB" apply "$MASKORB/patches/orbslam3_hand_mask.patch"
  echo "== core patch applied"
fi

# 2) Masked example
cp "$MASKORB/patches/stereo_inertial_tum_vi_masked.cc" \
   "$ORB/Examples/Stereo-Inertial/stereo_inertial_tum_vi_masked.cc"
echo "== example installed"

# 3) C++14 fix: recent Pangolin headers (sigslot) require C++14, while the
#    ORB-SLAM3 v1.0 CMakeLists selects -std=c++11. Harmless if already fixed.
if grep -q -- "-std=c++11" "$ORB/CMakeLists.txt"; then
  sed -i 's/-std=c++11/-std=c++14/g; s/COMPILER_SUPPORTS_CXX11/COMPILER_SUPPORTS_CXX14/g' "$ORB/CMakeLists.txt"
  echo "== CMakeLists switched to -std=c++14 (needed by recent Pangolin)"
fi

# 4) CMake target (clone the stock stereo_inertial_tum_vi block)
python3 - "$ORB" <<'PY'
import sys
from pathlib import Path

orb = Path(sys.argv[1])
p = orb / "CMakeLists.txt"
text = p.read_text()
if "stereo_inertial_tum_vi_masked" in text:
    print("== cmake target already present")
    raise SystemExit(0)

marker = "Examples/Stereo-Inertial/stereo_inertial_tum_vi.cc"
idx = text.find(marker)
if idx < 0:
    raise SystemExit("could not find stereo_inertial_tum_vi.cc in CMakeLists")
start = text.rfind("add_executable", 0, idx)
rest = text[start:]
end_rel = rest.find("\n\n", rest.find("target_link_libraries"))
block = rest[:end_rel]
new_block = block.replace("stereo_inertial_tum_vi", "stereo_inertial_tum_vi_masked")
text = text[: start + end_rel] + "\n" + new_block + text[start + end_rel:]
p.write_text(text)
print("== cmake target inserted")
PY

echo "OK: now build with e.g."
echo "  cd $ORB/build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j\$(nproc) stereo_inertial_tum_vi_masked"
