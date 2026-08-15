# 服务器操作清单（L40S）

假设：你已经能登录、conda 能用、`nvidia-smi` 能看到 L40S。下面只做复现，不装机、不装驱动。

全程一个环境：`conda activate stablehand`。  
数据根目录默认 `/data/stablehand`（没有这块盘就改成你的大盘路径，全文替换即可）。

---

## 0. 先定路线，再占磁盘

| 路线 | 空闲磁盘 | 做什么 |
|---|---|---|
| A | 30 GB | 不下载数据集，证明这台机能训 |
| B（交实验走这条） | **1 TB** | HOT3D Aria + ARCTIC ego，QN 只训 HOT3D |
| C | **12 TB+** | 论文 8 库 QN，现在不要做 |

L40S 48 GB：训 QN/DiT 用论文原值 `batch 16 + bf16`。DA3 **禁止 150 帧一次进卡**，滑窗 8 或 16。单卡：`export CUDA_VISIBLE_DEVICES=0`。

今天先注册（没账号后面全 403）：MANO、SMPL-X、ARCTIC、HOT3D/Project Aria。

---

## 1. 建目录、建 conda 环境

```bash
export SH=/data/stablehand
export REPO=~/fyuwor/stablehand          # 改成你 clone 后的路径
mkdir -p $SH/{mano,weights,hot3d,arctic,cache,outputs} /opt/code

cd $REPO
bash scripts/setup_server.sh             # 只做：建 conda 环境 + pip install -e .
conda activate stablehand
export CUDA_VISIBLE_DEVICES=0
python -c "import torch,stablehand; print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1024**3,1),'GB')"
# 应打印：NVIDIA L40S 44.x GB

cp configs/paths.server.example.yaml configs/paths.yaml
```

---

## 2. 不占数据集，先跑通（路线 A，必须先过）

```bash
conda activate stablehand
cd $REPO
pytest -q
python scripts/run_dummy_pipeline.py --device cuda --work $SH/outputs/dummy
```

`dummy_report.json` 里 `"ok": true` 再往下。这一步失败是环境问题，不要开始下 TB 数据。

---

## 3. 第三方权重（仍不下载数据集）

### MANO

从 https://mano.is.tue.mpg.de 下载 `mano_v1_2.zip`，解压后：

```bash
cp MANO_LEFT.pkl MANO_RIGHT.pkl $SH/mano/
```

### WiLoR

```bash
git clone --recursive https://github.com/rolpotamias/WiLoR.git /opt/code/WiLoR
mkdir -p /opt/code/WiLoR/mano_data
cp $SH/mano/MANO_RIGHT.pkl /opt/code/WiLoR/mano_data/
curl -L "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt" \
  -o $SH/weights/detector.pt
curl -L "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt" \
  -o $SH/weights/wilor_final.ckpt
```

### Depth Anything 3

```bash
conda activate stablehand
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git /opt/code/Depth-Anything-3
cd /opt/code/Depth-Anything-3 && pip install -e .
# 国内拉权重慢：export HF_ENDPOINT=https://hf-mirror.com
```

第一次跑 DA3 会再下 6–8 GB。许可 CC BY-NC。

---

## 4. HOT3D（路线 B 的主数据）

官方测试被试 GT **不公开**。评测用 HaWoR 的 27 条 Aria（`$REPO/configs/splits/hot3d_hawor_val.txt`）。  
**不要下 Quest，不要 `--data_types all`。**

27 条评测约 **80–150 GB**；其余有 GT 的 Aria 训练条约 **再加 300–600 GB**。

1. 在 https://www.projectaria.com/datasets/hot3D/ 取 `Hot3DAria_download_urls.json`（14 天过期），放到 `$SH/`。
2. clone https://github.com/facebookresearch/hot3d
3. 先下 27 条 val：

```bash
conda activate stablehand
cd /opt/code/hot3d/hot3d/data_downloader
VAL=$(tr '\n' ' ' < $REPO/configs/splits/hot3d_hawor_val.txt)
python dataset_downloader_base_main.py \
  -c $SH/Hot3DAria_download_urls.json \
  -o $SH/hot3d \
  --sequence_name $VAL \
  --data_types video_main_rgb,ground_truth,hand_data,mps_slam_trajectories,mps_slam_calibration
```

训练阶段：对「有公开 GT、且不在 val 列表」的 Aria 序列重复同一命令。

然后按仓库 `README.md` §6 做成 clip npz（WiLoR → DA3 滑窗 8/16 → 世界系 → `e_gt`），放到：

```
$SH/cache/hot3d/*.npz
$SH/cache/hot3d/train.txt
$SH/cache/hot3d/val.txt
```

DA3 提取：

```bash
export CUDA_VISIBLE_DEVICES=0
# infer_clip_poses(..., window=16)   # L40S 用 16；OOM 就改 8
```

一条 150 帧 clip 在 L40S 上大约 25–40 s。先只提 27 条 val，确认 npz 能读，再提训练集。

---

## 5. 训练（QN → 标定 σ → DiT → 评测）

长任务用 tmux，避免 SSH 断开停训：`tmux new -s sh`。

```bash
conda activate stablehand
cd $REPO
export CUDA_VISIBLE_DEVICES=0

python -m stablehand.train.train_qn \
  --cache-dir $SH/cache/hot3d \
  --out-dir $SH/outputs/qn \
  --max-steps 20000 --batch-size 16 --device cuda

python -m stablehand.train.calibrate_sigma \
  --cache-dir $SH/cache/hot3d \
  --qn-ckpt $SH/outputs/qn/qn_best.pt \
  --out $SH/outputs/sigma.json

# 把 sigma.json 里的两个数填进 --sigma
python -m stablehand.train.train_dit \
  --cache-dir $SH/cache/hot3d \
  --qn-ckpt $SH/outputs/qn/qn_best.pt \
  --sigma 24.95 4.32 \
  --out-dir $SH/outputs/dit_hot3d \
  --max-steps 30000 --batch-size 16 --bf16 --device cuda

python -m stablehand.eval.evaluate \
  --cache-dir $SH/cache/hot3d \
  --qn-ckpt $SH/outputs/qn/qn_best.pt \
  --dit-ckpt $SH/outputs/dit_hot3d/dit_best.pt \
  --sigma 24.95 4.32 \
  --split val \
  --out $SH/outputs/hot3d_metrics.json
```

L40S 上 DiT 大约 **10–16 小时**（论文 H100 是 6–8 小时）。batch 16 不要改。  
路线 B 的 QN 只训了 HOT3D，HOT3D W-MPJPE 目标约 **61.5 mm**，不是完整 8 库的 57.83。

评测要报论文数字，必须用 MANO 把状态解成 16 关节，不要用 108 维 RMS 冒充 W-MPJPE。

---

## 6. ARCTIC（Table 2）

只要 ego 图 + `raw_seqs` + meta，大约 **80–150 GB**。九路 2K（649 GB）不要下。

协议：训 s01/s02/s04/s06–s10，评 **s05**，s03 无公开 GT。s05 不能进 QN 训练集。

QN **复用**第 5 步的 ckpt，DiT **另训一份**：

```bash
python -m stablehand.train.train_dit \
  --cache-dir $SH/cache/arctic \
  --qn-ckpt $SH/outputs/qn/qn_best.pt \
  --sigma 24.95 4.32 \
  --out-dir $SH/outputs/dit_arctic \
  --max-steps 30000 --batch-size 16 --bf16 --device cuda
```

论文 s05：W-MPJPE **124.59**，另报 MRRPE。

---

## 7. 不要做的事

- 不要下 HOT3D Quest、ARCTIC 全视角、Ego-Exo4D 整包（14 TiB）
- 不要在训练循环里现场跑 WiLoR/DA3
- 不要用 GT q 训 DiT 还声称对齐主表
- 不要把 QN 和 DiT 一起更新
- 路线 C（8 库、数 TB）等路线 B 数字出来再谈

公式、切分、增强、消融、论文缺口：`README.md`、`docs/PAPER_GAPS.md`。
