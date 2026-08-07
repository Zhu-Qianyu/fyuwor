# maskorbslam

把 **HaWoR 的手部遮罩（hand-masked SLAM）思想**移植进 **ORB-SLAM3 Stereo-Inertial**：
egocentric 视频里近处的大手是动态物体，落在手上的 ORB 特征会污染跟踪与 BA。
HaWoR 对 masked DROID-SLAM 的处理方式，这里等价地做进 ORB-SLAM3 —— 逐帧手部
mask 内的关键点在描述子计算之前直接丢弃。

```
左/右目图像 ──► YOLO 手部检测(+可选 MANO 渲染mask) ──► 每帧 mask PNG
                                                        │
TUM-VI 图像+IMU ──► stereo_inertial_tum_vi_masked ──────┴──► 轨迹 (EuRoC 格式)
                    (打过 mask 补丁的 ORB-SLAM3)
```

本目录自包含，可整体拷出作为独立仓库使用（依赖：一个 ORB-SLAM3 源码检出 +
Python `ultralytics` / `opencv-python` / `numpy`）。

## 组成

| 文件 | 说明 |
|------|------|
| `patches/orbslam3_hand_mask.patch` | ORB-SLAM3 核心补丁（见下） |
| `patches/stereo_inertial_tum_vi_masked.cc` | 无 GUI 的 TUM-VI 双目+IMU 示例，逐帧加载 mask |
| `scripts/apply_patches.sh` | 一键打补丁 + 安装示例 + 插入 CMake 目标 |
| `gen_hand_masks.py` | 生成左右目手部 mask（YOLO 框 + 可选 HaWoR MANO mask） |
| `run_maskorbslam.py` | 端到端：生成 mask → 跑 masked ORB → 输出轨迹 |
| `tests/` | ORBextractor mask 过滤功能测试（`bash tests/run_test.sh`） |

## 核心补丁做了什么

对 ORB-SLAM3（`UZ-SLAMLab/ORB_SLAM3` v1.0，6 个文件，+102 行）：

1. **`ORBextractor`**：`operator()` 原本忽略 `_mask` 参数；现在实现它——
   金字塔各层关键点乘回原始分辨率后查 mask，命中非零像素的关键点在
   **描述子计算之前**删除（不会产生 mask 边界伪角点，优于把像素涂黑）。
   另加 `SetMask()` 持久 mask 成员，`_mask` 为空时生效。
2. **`Tracking::SetStereoMasks(maskL, maskR)`**：把 mask 分发给左右目
   extractor。`GrabImageStereo` 在调用线程内同步执行，因此在 `TrackStereo`
   前设置 mask 无竞态。
3. **`System::SetStereoMasks(maskL, maskR)`**：外部入口。mask 会在
   `TrackStereo` 内与图像做**完全相同**的 rectify / resize（最近邻），
   保证像素对齐；传空 Mat 关闭遮罩。

示例程序 `stereo_inertial_tum_vi_masked` 在 TUM-VI 例子基础上：headless、
单序列、多两个参数（左右 mask 目录），按帧时间戳 `<ts>.png` 加载 mask，
缺文件则该帧不遮罩。

## 使用

### 1. 打补丁并编译

```bash
git submodule update --init thirdparty/ORB_SLAM3   # 或任一 ORB-SLAM3 检出
bash maskorbslam/scripts/apply_patches.sh          # [可选参数: ORB_SLAM3 路径]

cd thirdparty/ORB_SLAM3
# 首次需先构建 Thirdparty (DBoW2/g2o/Sophus) 与解压词表, 见其 build.sh
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc) stereo_inertial_tum_vi_masked
```

### 2. 生成手部 mask

检测器与 HaWoR/WiLoR 同款（`weights/external/detector.pt`）：

```bash
# 左目: 可叠加 HaWoR 渲染的 MANO mask（更贴合手形）
python maskorbslam/gen_hand_masks.py \
  --images work/tumvi/mav0/cam0/data --out work/masks/cam0 \
  --detector weights/external/detector.pt \
  --mano-masks <seq>/tracks_0_200/model_masks.npy

# 右目: 仅检测框（HaWoR 只在左目跑）
python maskorbslam/gen_hand_masks.py \
  --images work/tumvi/mav0/cam1/data --out work/masks/cam1 \
  --detector weights/external/detector.pt
```

`--pad 0.15`（框外扩比例）与 `--dilate 15`（像素膨胀半径）默认即可；
手越大/越糊可加大。

### 3. 跑 SLAM

```bash
./thirdparty/ORB_SLAM3/Examples/Stereo-Inertial/stereo_inertial_tum_vi_masked \
  thirdparty/ORB_SLAM3/Vocabulary/ORBvoc.txt orb_settings.yaml \
  work/tumvi/mav0/cam0/data work/tumvi/mav0/cam1/data \
  work/tumvi/timestamps.txt work/tumvi/imu.txt \
  work/masks/cam0 work/masks/cam1 maskorb
# 输出 f_maskorb.txt / kf_maskorb.txt (EuRoC 格式, Twb)
```

或一条命令（含 mask 生成）：

```bash
python maskorbslam/run_maskorbslam.py \
  --tumvi work/tumvi --settings orb_settings.yaml \
  --detector weights/external/detector.pt \
  --mano-masks <seq>/tracks_0_200/model_masks.npy
```

TUM-VI 输入可用本仓库 `fyuwor.prepare_stereo_imu` 生成
（`mav0/cam{0,1}/data/<ts_ns>.png` + `timestamps.txt` + `imu.txt`）。

## 已做验证

在 Ubuntu 24.04 / g++ 13 / OpenCV 4.6 / Pangolin 0.9.1 下：

- 补丁后的 ORB-SLAM3 v1.0（`4452a3c`）完整编译通过，
  `stereo_inertial_tum_vi_masked` 可执行；
- `tests/test_mask.cc` 功能测试通过：合成图上无 mask 时手部区域含 197 个
  关键点，启用 mask（参数与 `SetMask` 两种路径）后均为 0，关键点/描述子
  数量一致（1003 → 806）。

尚未做的：真实序列端到端轨迹 A/B（需要双目+IMU 数据与标定，见下）。

## 验证建议（A/B）

同一序列分别跑原版 `stereo_inertial_tum_vi_headless` 与
`stereo_inertial_tum_vi_masked`，比较：

- 轨迹 ATE / 尺度稳定性（有 GT 时），或与 IMU 积分的一致性；
- 跟踪丢失次数、`Fail to track local map!` 日志；
- 手大量入画片段的轨迹抖动。

预期：手占画面比例大、运动快的片段收益最明显；手小或纹理丰富的场景差异有限。

## 已知限制

- mask 只影响特征提取；已建图的地图点不会被回溯删除（跨帧被手短暂遮挡的
  背景点仍可复用，这是期望行为）。
- 检测漏检的帧没有遮罩（与 HaWoR 行为一致，其 mask 也来自检测/渲染）。
- `SetStereoMasks` 仅接入 stereo / stereo-inertial 路径；单目路径未接。

## 许可

`patches/` 下代码修改自 ORB-SLAM3，遵循其 **GPLv3**。Python 脚本同仓库许可。
