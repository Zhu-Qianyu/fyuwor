# 部署到 `pipelines/camera_pose`

目标路径：

```
/home/qian/world-ego-annotation/pipelines/camera_pose/
├── maskorbslam/          # 本项目（脚本 / 补丁 / README）
└── ORB_SLAM3/            # 打过 hand-mask 补丁的 ORB-SLAM3（由部署脚本拉取）
```

## 在服务器上执行

```bash
# 1) 拿到源码（任选其一）
git clone -b cursor/maskorbslam-02d7 https://github.com/Zhu-Qianyu/fyuwor.git /tmp/fyuwor
# 或: cd /path/to/fyuwor && git fetch && git checkout cursor/maskorbslam-02d7

# 2) 部署（默认 DEST 即 camera_pose/maskorbslam；BUILD=1 顺带编译）
bash /tmp/fyuwor/maskorbslam/scripts/deploy_to_camera_pose.sh
# 完整构建：
BUILD=1 bash /tmp/fyuwor/maskorbslam/scripts/deploy_to_camera_pose.sh

# 自定义路径：
DEST=/home/qian/world-ego-annotation/pipelines/camera_pose/maskorbslam \
ORB_DEST=/home/qian/world-ego-annotation/pipelines/camera_pose/ORB_SLAM3 \
BUILD=1 bash /tmp/fyuwor/maskorbslam/scripts/deploy_to_camera_pose.sh
```

依赖：`git` `rsync` `cmake` `g++` `libopencv-dev` `libeigen3-dev` Pangolin、以及 Python 侧的 `ultralytics` / `opencv-python` / `numpy`（可复用 hawor conda 环境）。

部署完成后二进制在：

```
/home/qian/world-ego-annotation/pipelines/camera_pose/ORB_SLAM3/Examples/Stereo-Inertial/stereo_inertial_tum_vi_masked
```

文档与入口：`/home/qian/world-ego-annotation/pipelines/camera_pose/maskorbslam/README.md`
