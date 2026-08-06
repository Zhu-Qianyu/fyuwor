"""Extract 501-frame stereo TUM-VI inputs for the fyuwor scale estimation."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fyuwor.prepare_stereo_imu import prepare_tumvi_stereo_imu

TD = ROOT.parent / "test_dataset"
prepare_tumvi_stereo_imu(
    TD / "input/418e3f4f_v3_0035_w00/left.h264",
    TD / "input/418e3f4f_v3_0035_w00/right.h264",
    TD / "otherfiles/418e3f4f_v3_0035_w00/cam_timestamps.csv",
    TD / "otherfiles/418e3f4f_v3_0035_w00/imu.csv",
    TD / "output/fyuwor/work/left_500/tumvi",
    max_frames=501,
)
print("TUMVI_500_DONE")
