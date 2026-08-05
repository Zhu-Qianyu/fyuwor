#!/usr/bin/env bash
set -euo pipefail
ORB=/home/m1836/fyuwor/thirdparty/ORB_SLAM3
FY=/home/m1836/fyuwor

ln -sfn "$FY/_DATA/detector.pt" "$FY/weights/external/detector.pt"

cp "$ORB/Examples/Stereo-Inertial/stereo_inertial_tum_vi.cc" \
   "$ORB/Examples/Stereo-Inertial/stereo_inertial_tum_vi_headless.cc"
sed -i 's/ORB_SLAM3::System::IMU_STEREO, true,/ORB_SLAM3::System::IMU_STEREO, false,/' \
  "$ORB/Examples/Stereo-Inertial/stereo_inertial_tum_vi_headless.cc"

python3 <<'PY'
from pathlib import Path
p = Path("/home/m1836/fyuwor/thirdparty/ORB_SLAM3/CMakeLists.txt")
text = p.read_text()
if "stereo_inertial_tum_vi_headless" in text:
    print("cmake already has headless target")
else:
    marker = "Examples/Stereo-Inertial/stereo_inertial_tum_vi.cc"
    idx = text.find(marker)
    if idx < 0:
        raise SystemExit("could not find stereo_inertial_tum_vi.cc in CMakeLists")
    # find start of this add_executable block
    start = text.rfind("add_executable", 0, idx)
    # find next add_executable or end-ish after target_link_libraries closing
    rest = text[start:]
    # take until blank line after target_link_libraries
    end_rel = rest.find("\n\n", rest.find("target_link_libraries"))
    block = rest[:end_rel]
    new_block = block.replace("stereo_inertial_tum_vi", "stereo_inertial_tum_vi_headless")
    text = text[: start + end_rel] + "\n" + new_block + text[start + end_rel :]
    p.write_text(text)
    print("inserted headless cmake target")
PY

cd "$ORB/build"
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)" stereo_inertial_tum_vi_headless
ls -lh "$ORB/Examples/Stereo-Inertial/stereo_inertial_tum_vi_headless"
echo HEADLESS_OK
