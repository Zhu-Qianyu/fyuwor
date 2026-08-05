# fyuwor

基于 **HaWoR 手部重建** + **ORB-SLAM3 Stereo-Inertial 相机位姿** 的 egocentric 双手世界系标注管线。

> **不修改** 原 HaWoR 仓库（`/home/m1836/HaWoR` / `F:\projects_backup\egodata\hawor`）。  
> 本仓库在 WSL：`/home/m1836/fyuwor`，Windows 侧同步：`F:\projects_backup\egodata\fyuwor`。

## 架构

```
left video ──► HaWoR detect/track/MANO/infiller ──► 世界系双手
right video ┐
IMU + calib ┴──► ORB-SLAM3 Stereo-Inertial ──► hawor_slam_w_scale_*.npz (scale=1)
```

手部估计完整复用复制进来的 HaWoR 代码；相机轨迹由 ORB-SLAM3 双目+IMU 提供（米制、重力对齐），再写成 HaWoR 原有 `load_slam_cam` 可读的 npz。

## 目录

| 路径 | 说明 |
|------|------|
| `hawor/` `lib/` `infiller/` `scripts/` `_DATA/` | 从 HaWoR **复制**的推理代码（未改原仓库） |
| `weights/` | 权重（与原仓库 hardlink，不重复占盘） |
| `thirdparty/ORB_SLAM3/` | 已编译的 ORB-SLAM3 |
| `fyuwor/` | 融合层：标定转换、TUM-VI 数据准备、轨迹→npz |
| `run_fyuwor.py` | 入口 |

## 环境

沿用原 HaWoR 的 conda 环境 `hawor`：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hawor
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
cd /home/m1836/fyuwor
```

编译无 GUI 的 ORB 可执行文件（只需一次）：

```bash
bash /mnt/f/projects_backup/egodata/fyuwor/scripts/build_orb_headless.sh
# 或: bash scripts/build_orb_headless.sh  （若已同步到 WSL）
```

## 运行示例

```bash
python run_fyuwor.py \
  --video_path /mnt/f/projects_backup/egodata/test_dataset/input/418e3f4f_v3_0035_w00/left.h264 \
  --right_video /mnt/f/projects_backup/egodata/test_dataset/input/418e3f4f_v3_0035_w00/right.h264 \
  --calib /mnt/f/projects_backup/egodata/test_dataset/input/418e3f4f_v3_0035_w00/calib.yaml \
  --cam_timestamps /mnt/f/projects_backup/egodata/test_dataset/otherfiles/418e3f4f_v3_0035_w00/cam_timestamps.csv \
  --imu /mnt/f/projects_backup/egodata/test_dataset/otherfiles/418e3f4f_v3_0035_w00/imu.csv \
  --img_focal 688.4532694632645 \
  --max_frames 200
```

输出在视频同名序列目录下（与 HaWoR 相同）：`SLAM/hawor_slam_w_scale_*.npz`、`world_space_res.pth`、`mano_21joints_world.json`。

## 说明

- ORB-SLAM3 输出 `scale=1.0`（立体+IMU 已是米制），不再使用 Metric3D / DROID-SLAM。
- HaWoR 手部分支仍按针孔焦距处理左目；鱼眼畸变主要在 ORB 位姿分支用 Kannala-Brandt 建模。
- 原 HaWoR 项目保持不动，可继续单独使用。
