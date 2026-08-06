# fyuwor

**fyuwor** = HaWoR「全加」手部 + 时变双目尺度 + IMU 重力对齐 的 egocentric 双手世界系融合管线。

> 仓库：https://github.com/Zhu-Qianyu/fyuwor  
> 本版本（v0.2）覆盖旧「HaWoR 手部 + ORB-SLAM3」定义。

## 方法

两个已各自验证的改进的组合：

1. **手部**：HaWoR 全加运行（鱼眼标定投影修左手偏移 + MANO 时序平滑）。
2. **相机轨迹**：
   - **时变米制尺度**：对帧对做双目 3D–3D（Horn/SE3）拟合，用平移模长比  
     `s_k = |t_stereo| / |t_slam|`，滑动中值拟合逐帧尺度曲线 `s(t)`，可吸收 SLAM 尺度漂移。
   - **重力对齐**：准静止 IMU 加速度窗口，把世界系下方向对齐到 `[0,0,-1]`。

手部不做整体相似变换，而是**逐帧重锚定**到校正后的相机位姿，保留 MANO 的手–相机偏移：

```text
p'_{k+1} = p'_k + s_mid (p_{k+1} - p_k)                 # 时变尺度积分
t'_i     = R_align (p'_i - p'_0) + p'_0                  # 重力旋转
R'_i     = R_align R_i
x'_w     = R_align ((x_w - t_i + p'_i) - p'_0) + p'_0    # 手部重锚定
```

## 快速开始

```bash
# 环境：conda env with numpy / opencv / pyyaml / matplotlib
# （可复用 HaWoR 的 hawor 环境）

export FYUWOR_EGO=/path/to/egodata   # 可选：默认取仓库父目录为 egodata

# 1) 准备双目帧 + IMU（TUM-VI 布局）
python -c "
from pathlib import Path
from fyuwor.prepare_stereo_imu import prepare_tumvi_stereo_imu
ego = Path('$FYUWOR_EGO')
prepare_tumvi_stereo_imu(
    ego/'test_dataset/input/<seq>/left.h264',
    ego/'test_dataset/input/<seq>/right.h264',
    ego/'test_dataset/otherfiles/<seq>/cam_timestamps.csv',
    ego/'test_dataset/otherfiles/<seq>/imu.csv',
    ego/'test_dataset/output/fyuwor/work/tumvi',
    max_frames=501,
)
"

# 2) 融合（默认读 egodata 下全加输出）
python run_fyuwor.py \
  --hawor-dir \$FYUWOR_EGO/test_dataset/output/hawor_fisheye_calib_smooth_500 \
  --tumvi \$FYUWOR_EGO/test_dataset/output/fyuwor/work/left_500/tumvi \
  --calib \$FYUWOR_EGO/camera_pose/data/input/calib.yaml \
  --gt-dir \$FYUWOR_EGO/test_dataset/output/<seq> \
  --out-dir \$FYUWOR_EGO/test_dataset/output/fyuwor
```

或：`bash scripts/run_fyuwor.sh`

## 输出

| 文件 | 说明 |
|------|------|
| `fyuwor_head_state.npz` | 校正后相机轨迹（含 `scale_curve`） |
| `fyuwor_hand3d.npz` | 重锚定后的双手 21 关节 |
| `fyuwor_camera_extrinsics.npz` | `T_cam2world` |
| `fyuwor_metrics.json` | 相对 GT 的轨迹 / 手部指标 |

## 目录

| 路径 | 说明 |
|------|------|
| `run_fyuwor.py` | 融合入口 |
| `fyuwor/scale_horn.py` | Horn 3D–3D → 时变尺度曲线 |
| `fyuwor/scheme_c_helpers.py` | 几何 / 双目 / IMU 重力 helpers（自包含） |
| `fyuwor/prepare_stereo_imu.py` | 双目帧 + IMU 抽取 |
| `scripts/run_fyuwor.sh` | WSL conda 一键运行 |

仓库中仍可能保留 HaWoR 推理代码副本（`hawor/`、`lib/` 等）用于本地手部全加复现；**当前官方定义的 fyuwor 入口是上述融合管线**，不再依赖 ORB-SLAM3 作为相机位姿源。

## 许可与依赖

- 手部模型 / MANO / HaWoR 权重遵循各自原仓库许可，不随本仓库分发（见 `.gitignore`）。
- 运行依赖：`numpy`, `opencv-python`, `pyyaml`, `matplotlib`。
