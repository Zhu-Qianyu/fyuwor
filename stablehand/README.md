# StableHand 复现手册（论文未开源）

对照论文：Zeng et al., *StableHand: Quality-Aware Flow Matching for World-Space Dual-Hand Motion Estimation from Egocentric Video*, arXiv:2605.18553。

官方仓库 https://github.com/huajian-zeng/stablehand 写明 **录用后才放代码**。本目录是按论文正文 + 附录把公式、模块、训练顺序、评测协议钉死的复现工具包，不是官方权重。

**服务器上只按这个做：** [`docs/SERVER_PLAYBOOK.md`](docs/SERVER_PLAYBOOK.md)（L40S、conda、数据、训练、评测）。本文是对照手册（公式、体积、切分、缺口）。不讲装机、不讲驱动。所有环境只用 conda。

---

## 0. 先看完再下载（磁盘 / 账号 / 三条路线）

**不要一上来就把 8 个数据集全下了。** Quality Network 的 8 库预训练合计大约 **800 万–1000 万帧**，原始视频加标注是 **数 TB 到十几 TB**。论文主表其实可以在小得多的子集上先复现。

先在仓库里跑（不占磁盘）：

```bash
cd /path/to/stablehand
python scripts/check_disk.py
```

### 0.1 体积总表（必须提前知道）

| 东西 | 体积 | 你要不要下 |
|---|---|---|
| conda 环境 `stablehand` | **15–25 GB** | 必须 |
| 可选 conda 环境 `wilor` | 8–12 GB | 仅当 WiLoR 在主环境跑不起来 |
| MANO v1.2 | **< 0.1 GB** | 必须，要注册 |
| WiLoR `detector.pt` + `wilor_final.ckpt` | **~2.5 GB** | 必须 |
| Depth Anything 3 Nested-Giant-Large | **6–8 GB** | 必须，CC BY-NC |
| HOT3D Aria **评测 27 条**（HaWoR 列表） | **80–150 GB** | 最小真实评测 |
| HOT3D Aria **其余有 GT 的训练序列** | **再加 300–600 GB** | 训练 HOT3D 上的 DiT |
| HOT3D 全量 Aria+Quest+资产 | **1.5–2.5 TB** | **不要下**，Quest 本复现不用 |
| ARCTIC 第一人称图 + `raw_seqs` + meta | **80–150 GB** | 要复现 Table 2 |
| ARCTIC 九路 2K 原图 | **649 GB** | **不要下** |
| Re:InterHand 第一人称 + MANO | **~234 GB** | 仅完整 QN |
| H2O 第一人称 RGB-D + MANO | **50–100 GB** | 仅完整 QN |
| HOI4D RGB + MANO | **50–200 GB**（完整 RGB-D ~1 TB） | 仅完整 QN |
| EgoDex | **~1.7 TB** | 仅完整 QN Tier-2 |
| EgoVerse | **1.5–3+ TB** | 仅完整 QN Tier-2，要 AWS 钥匙 |
| Ego-Exo4D 官方 recommended | **14 TiB** | **禁止整包下** |
| Ego-Exo4D 只滤 ego+手标注 | 估计 **2–5 TB** | 仅完整 QN Tier-2 |
| 预处理缓存（WiLoR+DA3 特征） | **再加 50–200 GB** | 训练前必须有，建议 NVMe |

预处理本身也极慢：论文 Table 9，一条 150 帧 clip 在 H100 上 DA3 **17.1 s** + WiLoR **10.0 s**。一万条 clip 就是量级 **3 天 GPU** 只做提取。

### 0.2 今天就去注册的账号（审批经常要 1–3 天）

1. MANO：https://mano.is.tue.mpg.de  
2. SMPL-X（ARCTIC 工具链会要）：https://smpl-x.is.tue.mpg.de  
3. ARCTIC：https://arctic.is.tue.mpg.de/register.php  
4. HOT3D / Project Aria：https://www.projectaria.com/datasets/hot3D/ （下载链接 **14 天过期**）  
5. H2O：https://h2odataset.ethz.ch  
6. HOI4D：https://hoi4d.github.io  
7. Re:InterHand：https://mks0601.github.io/ReInterHand/  
8. Ego-Exo4D 许可：https://ego-exo4d-data.org （约 2 天）  
9. EgoVerse：https://egoverse.ai / https://github.com/GaTech-RL2/EgoVerse  

没有这些账号，后面的下载命令会直接 403。

### 0.3 三条复现路线（先选一条，不要混着下）

**路线 A — 先打通代码（推荐第一天做）**

- 磁盘：**20–30 GB**（conda + 本仓库）
- 数据：合成 clip，不下载任何学术数据集
- 得到：QN / DiT 能反传、Euler ODE 能跑
- **得不到论文数字**

**路线 B — 复现论文主表，QN 只在 HOT3D 上训（推荐你要交实验时走这条）**

- 磁盘：**500 GB–1 TB**
- 数据：HOT3D Aria（训练+27 条评测）+ ARCTIC 第一人称（P2，评 s05）
- GPU：**L40S 48 GB 正好走这条**。训 QN/DiT 只读缓存，batch 16 很宽裕；DA3 提取用 8–16 帧滑窗
- 论文消融：QN 只训 HOT3D 时 HOT3D W-MPJPE = **61.54**，完整 8 库是 **57.83**。路线 B 已经能对上「质量感知 flow matching」这套方法，只是 QN 弱 3.7 mm。

**路线 C — 论文原版 8 库 QN**

- 磁盘：**8–20 TB**
- 时间：下载按周计
- 只有磁盘、带宽、许可都齐了再做。Ego-Exo4D / EgoDex / EgoVerse 每一项都是 TB 级。

### 0.4 上机顺序

完整命令在 [`docs/SERVER_PLAYBOOK.md`](docs/SERVER_PLAYBOOK.md)。L40S 48 GB：训 QN/DiT 用论文原值 batch 16 + bf16；DA3 滑窗 8 或 16，不要 150 帧一次进卡。DiT 大约 10–16 小时（论文 H100 是 6–8 小时）。

---

## 1. 论文方法对照（你要搭的就是这一套）

输入：第一人称视频 \(V=\{I_t\}_{t=1}^{T}\)，\(T=150\)。

冻结模块（不训练）：

| 符号 | 是什么 | 本复现用的权重 |
|---|---|---|
| \(M\) | 逐帧手估计 | **WiLoR** 官方 `wilor_final.ckpt` |
| \(G\) | 几何 / 相机 | **Depth Anything 3** `DA3NESTED-GIANT-LARGE` |

每只手每帧状态 \(x^h_t=(p^3, r^6, \theta^{45})\in\mathbb{R}^{54}\)：世界系腕部平移、6D 腕旋转、MANO 手指轴角。双手 \(x\in\mathbb{R}^{T\times 108}\)。

WiLoR 给出相机系 MANO \(y^h_t\in\mathbb{R}^{54}\) 和 ViT-H 特征 \(f^h_t\in\mathbb{R}^{1280}\)。DA3 给出相机位姿 \(g_t\in\mathbb{R}^{9}\) 和场景 token \(s_t\in\mathbb{R}^{3072}\)。用 \(g_t\) 把 \(y\) 变到世界系得到 \(\bar y\)。

两个**要训**的模块，**必须按这个顺序**：

1. **Quality Network（先训，再冻死）**  
   \((\bar y, \delta, g)\to \hat e\in\mathbb{R}^{T\times 4}\)（毫米误差，不是 q）。  
   \(q=\exp(-\hat e/\hat\sigma)\)，\(\hat\sigma=p_{80}(\hat e)/\ln 10\)。  
   看不见的手硬置 \(q=0\)。  
   **故意不用** \(f^h_t\)（附录 Table 7：加视觉特征会变差）。

2. **Quality-aware DiT（QN 冻死后才训）**  
   四通道 \(q\) 同时驱动：逐通道前向 \(\alpha=1-(1-\tau)(1-q)\)、速度目标 \(u=(1-q)\odot(x_1-\varepsilon)\)、AdaLN、推理初始化 \(x_0=q\odot\bar y+(1-q)\odot\varepsilon\)。  
   每帧 4 个 token（左腕/左指/右腕/右指），8 层、宽 512、8 头、4×GeGLU。  
   损失 \(L=L_{FM}+0.1 L_{smooth}+5.0 L_{wrist}\)。  
   推理 20 步 Euler。

实现入口：

- 公式：`src/stablehand/geometry/quality.py`、`src/stablehand/flow/`
- 网络：`src/stablehand/models/quality_net.py`、`dit.py`
- 训练：`python -m stablehand.train.train_qn` / `train_dit`

---

## 2. 目录怎么放

服务器（主路径）：

```
/data/stablehand/
  mano/                 MANO_LEFT.pkl  MANO_RIGHT.pkl
  weights/              detector.pt    wilor_final.ckpt
  hot3d/                Aria VRS / GT / 导出的 rgb
  arctic/               arctic_data/
  extra/                路线 C 才用
  cache/                预处理后的 clip npz（训练只读这里）
  outputs/              ckpt / sigma.json / 指标
/opt/code/WiLoR
/opt/code/Depth-Anything-3
```

```bash
cp configs/paths.server.example.yaml configs/paths.yaml
# 按实际挂载改 data_root
```

本机 Windows 只作备份时，把 `/data/stablehand` 换成 `D:/data/stablehand`，用 `configs/paths.example.yaml`。

---

## 3. Conda 环境（全部用 conda，不要用系统 Python）

服务器：

```bash
cd ~/fyuwor/stablehand
bash scripts/setup_server.sh
conda activate stablehand
python -c "import torch, stablehand; print(torch.__version__, torch.cuda.get_device_name(0))"
```

`envs/environment.yml` 写死：

- Python **3.10**
- PyTorch **≥2.4 + CUDA 12.1**（L40S / Ada / H100 都走这条）
- 再 `pip install -e .`

本机没有 GPU 时的烟测：把 yml 里 `pytorch-cuda=12.1` 删掉，然后 `python scripts/run_dummy_pipeline.py --device cpu`。Windows 本机若要建环境，用 `scripts/setup.ps1`。

### 3.1 第二个环境 `wilor`（可选）

官方 WiLoR README 是 PyTorch 2.0 + CUDA 11.7。多数情况主环境就能跑 WiLoR。如果 `import` 或 ckpt 对不上，再单独建：

```bash
conda env create -f envs/environment_wilor.yml
conda activate wilor
cd /opt/code/WiLoR
pip install -r requirements.txt
```

**训练 QN/DiT 永远在 `stablehand` 环境。** `wilor` 只做逐帧提取。

### 3.2 验证公式（不需要数据）

```powershell
conda activate stablehand
cd D:\projects\lunwenppt\<本仓库>\stablehand
pytest -q
```

这些测试覆盖：Eq.1–4、Eq.8 的 q=0/q=1 两端、\(x_0\) 与训练前向在 \(\tau=0\) 对齐、W1、PA/W/WA-MPJPE、QN/DiT 反传、参数量量级（QN ~3.6M，DiT ~66.8M）。

---

## 4. 第三方权重（在下数据集之前做完）

### 4.1 MANO（没有它 WiLoR / 关节误差都算不了）

1. 注册并同意 https://mano.is.tue.mpg.de/license.html  
2. 下载 `mano_v1_2.zip`  
3. 解压后把 `MANO_LEFT.pkl`、`MANO_RIGHT.pkl` 放到 `D:\data\stablehand\mano\`  
4. **不要把 pkl 提交进 git**

### 4.2 WiLoR

```powershell
git clone --recursive https://github.com/rolpotamias/WiLoR.git D:\code\WiLoR
New-Item -ItemType Directory -Force D:\data\stablehand\weights
# 两个文件合计约 2.5 GB
curl.exe -L "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt" -o D:\data\stablehand\weights\detector.pt
curl.exe -L "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt" -o D:\data\stablehand\weights\wilor_final.ckpt
# 把 MANO_RIGHT.pkl 按 WiLoR README 再拷一份到 D:\code\WiLoR\mano_data\
```

许可：WiLoR 权重 CC-BY-NC-ND，还要遵守 Ultralytics / MANO。

每帧你要取出：

- `global_orient` (3) 轴角、`hand_pose` (15,3)、`pred_cam_t_full` (3) → 打成 54 维（见 `extract/wilor_extract.py` 的 `mano_aa_to_state54`）
- 左右手 `is_right`、检测是否存在 → \(\delta\in\{0,1\}^2\)
- ViT-H **pose token** 1280 维 → \(f^h_t\)。QN 不用它；DiT 交叉注意力要用。钩不到就先填 0，并在日志里警告。

### 4.3 Depth Anything 3

```powershell
conda activate stablehand
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git D:\code\Depth-Anything-3
cd D:\code\Depth-Anything-3
pip install -e .
# 第一次 inference 会从 HuggingFace 拉 6–8 GB
# 国内可: $env:HF_ENDPOINT="https://hf-mirror.com"
```

论文写的是 DA3，单 clip **17 s / H100**，和 Nested-Giant 对得上。默认：

```
depth-anything/DA3NESTED-GIANT-LARGE
```

它输出 OpenCV **w2c** `(N,3,4)`。我们转成 \(g_t=[\mathrm{rot6d}(R_{c2w}), t_{c2w}]\)（`geometry/world.py`）。

\(s_t\in\mathbb{R}^{3072}\)：Giant 骨干是 1536，论文没写怎么池化。本复现默认 **camera token ∥ mean-pool patch token = 1536+1536**。若你装的 DA3 暴露不了中间 token，`da3_extract.py` 会退回位姿/深度的傅里叶特征（**这是论文缺口**，主表数字可能对不齐，但训练能跑）。能 hook 编码器就不要用退回。

DA3 对 150 帧一次进 GPU 会爆显存。用滑动窗（默认 16 帧）拼位姿，见 `infer_clip_poses`。他们还有 DA3-Streaming（<12 GB）。

---

## 5. 数据集：一个一个装

### 5.1 HOT3D（主 benchmark，长时出手）

**事实：**

- 官方测试被试 `P0004, P0005, P0006, P0008, P0016, P0020` 的 GT **不公开**。
- 论文 Figure 5 写 FULL244 = 244 条 × 150 帧。官方没放这个 clip 列表。
- HaWoR 公开了 **27 条 Aria 评测序列**（本仓库 `configs/splits/hot3d_hawor_val.txt`）。我们用这 27 条切 \(T=150\) 做评测代理。论文 244 clip 是他们未公开的切片，数字会有偏差，协议一致。
- 训练：所有 **有公开 GT 的 Aria 序列**，去掉这 27 条。不要下 Quest。

**体积：** 一条 Aria 的 `main_vrs` 大约 1.7–1.8 GB，再加 MPS / GT。27 条评测大约 **80–150 GB**。其余训练 Aria 再加 **300–600 GB**。全量 Aria+Quest 是 **1.5–2.5 TB，别下**。

**下载：**

1. 在 https://www.projectaria.com/datasets/hot3D/ 点 Download，拿到 `Hot3DAria_download_urls.json`（14 天有效）  
2. clone https://github.com/facebookresearch/hot3d  
3. 先只下 27 条评测（复制 `configs/splits/hot3d_hawor_val.txt`）：

```powershell
conda activate stablehand
cd D:\code\hot3d\hot3d\data_downloader
python dataset_downloader_base_main.py `
  -c D:\data\stablehand\Hot3DAria_download_urls.json `
  -o D:\data\stablehand\hot3d `
  --sequence_name P0001_a68492d5 P0001_9b6feab7 P0014_8254f925 P0011_76ea6d47 P0014_84ea2dcc P0001_8d136980 P0012_476bae57 P0012_130a66e1 P0014_24cb3bf0 P0010_1c9fe708 P0002_2ea9af5b P0011_11475e24 P0010_0ecbf39f P0010_160e551c P0015_42b8b389 P0012_915e71c6 P0002_65085bfc P0011_47878e48 P0011_cee8fe4f P0002_016222d1 P0012_d85e10f6 P0012_119de519 P0010_41c4c626 P0012_f7e3880b P0009_02511c2f P0011_72efb935 P0010_924e574e `
  --data_types video_main_rgb,ground_truth,hand_data,mps_slam_trajectories,mps_slam_calibration
```

只要 RGB mp4 + 手 GT + 相机轨迹，**不要** 无脑 `--data_types all`（会多下几百 GB 点云）。

训练阶段对「有 GT 且不在 val 列表」的 Aria 序列重复同样命令。HaWoR 的 `hot3d/export_gt.py` 可以把 MANO / 相机导出成帧。

切 clip：30 fps，非重叠 150 帧窗，不足 150 的尾巴丢掉或右对齐。每条序列大约 2 分钟 → 大约 20+ 个 clip。27 条会多于 244；要对齐 FULL244 需要他们未公开的过滤。先把所有合法窗都留下，在论文里写清「HaWoR-27 切片」。

### 5.2 ARCTIC（主 benchmark，手-物遮挡）

**协议（论文附录 F，官方 P2）：**

| 集合 | 被试 |
|---|---|
| 训练 | s01 s02 s04 s06 s07 s08 s09 s10 |
| 验证 / 论文报告 | **s05**（34 条序列 → 155 个 \(T=150\) clip） |
| 测试 | s03，**GT 不公开**，不要拿来算表 |

**体积：**

- `raw_seqs` 215 MB（世界系 MANO / 相机，必须）  
- `meta` 91 MB  
- 九路 2K 原图 **649 GB — 不要下**  
- 只要 **egocentric** 相机：大约是 649/9 ≈ **70–80 GB** 原图，或 cropped 更小  
- 实用打包：**80–150 GB**

**下载：**

```powershell
# 按官方 https://github.com/zc-alexfan/arctic/blob/master/docs/data/README.md
# 先注册 ARCTIC / MANO / SMPL-X，再 export 账号密码
$env:ARCTIC_USERNAME="你的邮箱"
$env:ARCTIC_PASSWORD="..."
# 只拉 raw_seqs + meta + 第一人称图，不要 images 全量
```

用官方 `splits_json` 的 P2。图像只保留 ego 相机目录。30 fps 切 150 帧。s05 必须从 QN 预训练里剔除。

### 5.3 路线 C 才需要的 QN 语料（8 库，~10M 帧）

论文 Table 10。**Tier-1 有原生 MANO，Tier-2 只有 3D 关节，只给 QN 用，不给 DiT。**

| 库 | 帧数（论文） | 体积 | 怎么下 | 注意 |
|---|---|---|---|---|
| HOT3D | 1.5M | 见上 | 见 5.1 | 只用 ego |
| ARCTIC | 0.24M | 见上 | 见 5.2 | 只用 ego，hold-out s05 |
| Re:InterHand | 0.15M | 图像 217 GB + MANO 17 GB | https://mks0601.github.io/ReInterHand/ 的 `download_ego_per_*.py` | **只要 egocentric split** |
| H2O | 论文写 2.0M（官方全文 57 万多路帧） | ego 约 50–100 GB | https://h2odataset.ethz.ch ，`download_script.py --mode ego` | cam4 是头显 |
| HOI4D | 0.7M | RGB+标注 50–200 GB；完整 RGB-D ~1 TB | https://hoi4d.github.io | 右手偏差大（~10% 左手） |
| EgoDex | 2.3M | **5×300 GB + 200 + 16 ≈ 1.7 TB** | https://github.com/apple/ml-egodex | 25 关节，QN only |
| EgoVerse | 1.5M | **1.5–3+ TB** | https://github.com/GaTech-RL2/EgoVerse | 要 AWS；21 关节 |
| Ego-Exo4D | 1.6M（他们用的 ego 流） | 官方 recommended **14 TiB** | Ego4d CLI **务必加 filter** | 只要 ego + 手标注 |

路线 C 启动前确认：空闲磁盘 **> 12 TB**，下载带宽按周，许可齐。否则停在路线 B。

---

## 6. 离线预处理（训练阶段禁止再跑 WiLoR/DA3）

论文推理 27 s/clip 里 99% 是 DA3+WiLoR。训练如果在线提特征，H100 也会被提特征占满。正确做法：

对每条 \(T=150\) clip 写成一个 npz，字段必须是：

| key | shape | 含义 |
|---|---|---|
| `x1` | (150, 108) | GT 世界系双手状态（米） |
| `y_bar` | (150, 108) | WiLoR 观测变到世界系 |
| `delta` | (150, 2) | 左右是否检出 |
| `g` | (150, 9) | DA3 相机 \(R_{c2w}\) 6D + \(t\) |
| `scene` | (150, 3072) | 场景 token |
| `feat_l` / `feat_r` | (150, 1280) | WiLoR 特征 |
| `e_gt` | (150, 4) | Eq.1–2 的毫米误差，顺序 L_W, L_F, R_W, R_F |
| `valid` | (150, 2) | 该帧该手是否有 GT |

`scripts/pack_clip_cache.py` 会检查 shape。建议再缓存 `joints_gt` (150,2,16,3) 方便评测。

逐步：

1. 视频 → 150 帧 RGB  
2. WiLoR 逐帧 → 相机系 \(y\)、\(\delta\)、\(f\)（检出失败则 \(y=0,\delta=0,q=0\)）  
3. DA3 整段（滑窗）→ \(g,s\)  
4. `camera_to_world_mano` 得到 \(\bar y\)  
5. GT MANO（数据集自带 β）解 16 关节；WiLoR 用自己的 β 解关节  
6. `component_errors` 写 `e_gt`（内部米 → 毫米，\(r_0=85\) mm）  
7. `np.savez_compressed`  
8. `cache/train.txt` / `val.txt` 各一行一个文件名  

**增强（附录 E，QN 训练时开）：** 50% 原样；否则均匀抽 5 种：高斯、深度缩放、腕旋转抖动、手指锁死、整手 dropout。连续扰动按 \(q' = q\exp(-\Delta e/\sigma)\) 改质量；离散扰动把对应通道置 0。这样 \(q<0.1\) 的帧从 ~20% 升到 >50%。实现：`data/augment.py`。

---

## 7. 训练 Quality Network

论文：8 库、log-MSE + \(\lambda_W=1\) 的 1D Wasserstein、AdamW \(10^{-4}\)、wd 0.01、batch 16、1000 step warmup + cosine、grad clip 1、seed 42、bf16、单卡 H100。QN **3.6M**。

路线 B（只有 HOT3D 缓存）：

```powershell
conda activate stablehand
cd D:\projects\lunwenppt\<本仓库>\stablehand
python -m stablehand.train.train_qn `
  --cache-dir D:\data\stablehand\cache\hot3d `
  --out-dir D:\data\stablehand\outputs\qn `
  --max-steps 20000 `
  --batch-size 16 `
  --device cuda
```

路线 C：把 8 库的 npz 混在一个 `cache/qn_mix/`，同一命令。s05 / HaWoR-27 不能进训练集。

输入是 \((\bar y,\delta,g)\)，**不要把 \(f\) 拼进去**。输出 \(\hat e\)（毫米），不是 \(q\)。

---

## 8. 标定 \(\hat\sigma\)（部署和训 DiT 都要用预测误差）

```powershell
python -m stablehand.train.calibrate_sigma `
  --cache-dir D:\data\stablehand\cache\hot3d `
  --qn-ckpt D:\data\stablehand\outputs\qn\qn_best.pt `
  --split train `
  --out D:\data\stablehand\outputs\sigma.json
```

公式 \(\hat\sigma_\star=p_{80}(\hat e_\star)/\ln 10\)，\(\star\in\{W,F\}\)。论文在 HOT3D+WiLoR 上大约：

- 预测：\(\hat\sigma_W=24.95\) mm，\(\hat\sigma_F=4.32\) mm  
- GT：\(\sigma_W\approx 26.2\) mm，\(\sigma_F\approx 6.4\) mm  

Wasserstein 项就是为了让 \(p_{80}(\hat e)\) 对齐 \(p_{80}(e)\)。换估计器（HaMeR）必须重训 QN+DiT；只改 \(\sigma\) 几乎没用（Table 5：zero-shot +47 mm，满重训只 +4.3 mm）。

---

## 9. 训练 DiT（QN 冻死）

论文：每个 benchmark **单独**训一个生成模型；QN 共享。条件是 **QN 预测的 \(\hat q\)**，不是 oracle q（oracle 是消融上界 48.16 mm）。

```powershell
python -m stablehand.train.train_dit `
  --cache-dir D:\data\stablehand\cache\hot3d `
  --qn-ckpt D:\data\stablehand\outputs\qn\qn_best.pt `
  --sigma 24.95 4.32 `
  --out-dir D:\data\stablehand\outputs\dit_hot3d `
  --max-steps 30000 `
  --batch-size 16 `
  --bf16 `
  --device cuda
```

ARCTIC 换 `--cache-dir` 和 `--out-dir`，**同一份 QN ckpt**。

论文：单卡 H100，**6–8 小时** early-stop `eval/W-MPJPE`。总 step 没写；我们默认 30k + 每 500 step 看 val FM。你有 H100 就开到 loss 平台再停。batch 16、\(T=150\)、66.8M，24 GB 也能训。

推理（eval 脚本里已写）：

\[
x_0=\tilde q\odot \bar y+(1-\tilde q)\odot\varepsilon,\quad
\frac{dx}{d\tau}=v_\theta,\ \tau:0\to 1,\ 20\text{ 步 Euler}.
\]

不要做成 SDEdit 那种「所有通道同一噪声水平」。

---

## 10. 评测（对齐附录 G）

所有指标在 **有 GT 的帧** 上算，**不要**按检测失败滤掉（论文原话）。16 个 MANO 关节。单位：PA/W/WA/MRRPE 为 mm，AccEr 为 m/s²，\(f=30\)。

| 指标 | 定义 |
|---|---|
| PA-MPJPE | 每帧相似变换（R,t,s）后再算关节误差 |
| W-MPJPE | **第一帧**相似变换，再整段 MPJPE（看漂移） |
| WA-MPJPE | **整段**一个相似变换后再算 |
| AccEr | \(\|a_{t}-a^{gt}_{t}\|/(1/f)^2\)，\(a=j_{t+1}-2j_t+j_{t-1}\) |
| MRRPE | 只在 ARCTIC：两腕相对位移误差 |

```powershell
python -m stablehand.eval.evaluate `
  --cache-dir D:\data\stablehand\cache\hot3d `
  --qn-ckpt D:\data\stablehand\outputs\qn\qn_best.pt `
  --dit-ckpt D:\data\stablehand\outputs\dit_hot3d\dit_best.pt `
  --sigma 24.95 4.32 `
  --split val `
  --out D:\data\stablehand\outputs\hot3d_metrics.json
```

要报论文数字，必须用 MANO 把 \(x_1\) 解成关节（`geometry/mano_state.py`），不要用 108 维状态的 RMS 冒充 W-MPJPE。

### 论文主表（你的目标）

HOT3D（Table 1）：Ours PA 4.02 / W **57.83** / WA 21.02 / AccEr 3.83。最强公开基线 HaWoR W=71.89。

ARCTIC（Table 2，s05）：Ours PA 8.07 / W **124.59** / WA 32.66 / AccEr 4.67 / MRRPE 93.71。

路线 B（QN 只训 HOT3D）HOT3D W 预期约 **61.5**，不是 57.8。

---

## 11. 消融怎么复现（Table 3）

改配置重训，不要只改推理：

| 设定 | 改什么 |
|---|---|
| w/o quality schedule | `q_tilde = 0`（标准 CFM），W 升到 92.32 |
| 每手一个标量 q | 腕/指共用一个 q |
| w/o per-token AdaLN | 四个 token 共用一个 \(m_t\) |
| w/o smoothness | \(\lambda_{smooth}=0\) |
| w/o wrist term | \(\lambda_{wrist}=0\)（W 升到 70.52） |
| 每帧 1 个 token | 最伤，W=118.61 |
| QN 去掉时间自注意 | 换成逐帧 MLP |
| 推理 q = 检测 mask / 语料中位数 / oracle | 只换推理时的 q 来源 |

---

## 12. 论文没写死、本复现写进代码的缺口

写实验报告时把这些标成「复现假设」：

1. **HOT3D FULL244 列表未公开** → 用 HaWoR 27 条 Aria 切 150 帧。  
2. **总训练 step / epoch 未公开** → warmup 1000 + cosine，默认 20k（QN）/ 30k（DiT），按 val 早停。  
3. **\(s_t\) 3072 怎么从 DA3 取出未公开** → Giant 1536+1536；否则傅里叶退回。  
4. **DiT 交叉注意力的 KV 集合未公开** → 每帧 4 个条件 token：scene / cam / 左手 \([\bar y;f]\) / 右手。  
5. **QN 是「两手共享权重各跑一遍」还是「2T token 共享投影」** → 本复现是共享权重各跑一遍 + `[GEO]` + 相机 cross-attn。  
6. **β（MANO shape）不在 54 维状态里** → 解关节用数据集 / WiLoR 各自的 β。  
7. **Figure 6 的 post-hoc scale k=0.886** → 正式 W-MPJPE 已含首帧相似变换（含尺度），评测不再另乘 k。  
8. **DA3 滑窗长度 / 是否 streaming** 未公开 → 默认窗 16。  
9. **WiLoR 检测阈值** 未公开 → 跟官方 demo 默认。  

这些不会改变「质量感知 flow matching」结构；它们影响你能不能咬住 57.83 mm。

---

## 13. 硬件与时间

论文数字是单卡 **H100 80 GB**。你的卡是 **L40S 48 GB**，按下面估：

| 阶段 | 显存 | L40S 墙钟（估） | 论文 H100 |
|---|---|---|---|
| 路线 A dummy | <2 GB | 5 min | 5 min |
| 提取 27 条 HOT3D val（DA3 窗 8–16） | 20–40 GB | 大半天 | 数小时 |
| 提取 HOT3D 训练 Aria | 同上 | **2–4 天**量级 | 1–3 天 |
| 训 QN（HOT3D only） | <8 GB | 数小时 | 数小时 |
| 训 DiT 一个 benchmark | <12 GB，batch 16 | **约 10–16 小时** | 6–8 小时 |
| 推理（已缓存特征） | <4 GB | DiT ~0.3–0.5 s/clip | 0.23 s |
| 完整视频推理 | 滑窗占 20–40 GB | ~40–70 s/clip | 27 s |

论文 seed **42**。L40S 上 **保持 batch 16 + bf16**，不要因为 48 GB 就加 batch——论文超参就这样。显存压力只在 DA3。

---

## 14. 常见坑

1. **官方 HOT3D / ARCTIC 测试 GT 不在网上**，用它们的 test 被试算不出 Table 1/2。  
2. **单位**：状态用米，质量/指标用毫米，\(r_0=85\) mm。混用会让 \(\sigma\) 错一个数量级。  
3. **左撇子 MANO**：左手必须走 `MANO_LEFT`，WiLoR 还会在 x 上乘 \((2\cdot\mathrm{is\_right}-1)\)。  
4. **6D 旋转**用「旋转矩阵前两列」（HaMeR/WiLoR），不要用行约定。  
5. **QN 训完一定要冻**，DiT 阶段不要更新 QN。  
6. **DiT 必须吃 \(\hat q\)**，不要用 GT q 训再声称对齐主表。  
7. **DA3 许可 CC BY-NC**，商业用途不行。  
8. **conda 不要和 pip 系统包混用**。只 `conda activate stablehand`。  
9. **L40S 上 DA3 不要 150 帧一次进卡**，OOM 就先把窗改成 8。  
10. **先缓存再训练**。否则你以为在训 DiT，其实在跑 DA3。  
11. **SSH 断线**：训练放 `tmux`。多用户机器先 `CUDA_VISIBLE_DEVICES`。  
12. 路径在 yaml 里写 `/data/stablehand/...`，不要混进 Windows 盘符。  

---

## 15. 建议的日历（按操作，不按「几天」空话）

1. 注册全部账号（并行等审批）。  
2. 建 `stablehand` 环境，`pytest` + `run_dummy_pipeline.py`。  
3. 下 MANO、WiLoR、DA3，确认单张图 / 短视频能出 \(y,g\)。  
4. 只下 HOT3D 27 条 val，打通提取 → npz → 过拟合 1 个 clip。  
5. 下 HOT3D 训练 Aria，提特征，训 QN，标定 \(\sigma\)，训 DiT，算 HaWoR-27。  
6. 再下 ARCTIC ego + s05，换 cache 训第二个 DiT。  
7. 若磁盘 >12 TB 且主表已经接近，再考虑路线 C。  

---

## 16. 引用

```bibtex
@article{zeng2026stablehand,
  title={StableHand: Quality-Aware Flow Matching for World-Space Dual-Hand Motion Estimation from Egocentric Video},
  author={Zeng, Huajian and Yao, Chaohua and Zhang, Yuantai and Yang, Jiaqi and Potamias, Rolandos Alexandros and Zuo, Xingxing},
  journal={arXiv preprint arXiv:2605.18553},
  year={2026}
}
```

MANO / WiLoR / DA3 / HOT3D / ARCTIC / 各 QN 语料按各自许可引用。本目录不重新分发它们的权重或数据。
