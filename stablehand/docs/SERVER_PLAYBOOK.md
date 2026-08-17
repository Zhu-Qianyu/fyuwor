# 服务器操作清单（L40S）

代码要先拉到服务器。这个文件只在分支 `cursor/stablehand-repro-6cdf` 上，主仓库默认没有。  
数据：`/data/vla/datasets`。假设已能登录、conda 可用、能看到 L40S。

## 把代码放到 `/home/qian/chenyuwen`

```bash
ls /home/qian/chenyuwen
```

**目录是空的，或你就想让仓库占这个目录：**

```bash
cd /home/qian/chenyuwen
git clone -b cursor/stablehand-repro-6cdf https://github.com/Zhu-Qianyu/fyuwor.git .
source /home/qian/chenyuwen/stablehand/scripts/env_server.sh
```

**目录里已经有别的东西（不要覆盖）：**

```bash
cd /home/qian/chenyuwen
git clone -b cursor/stablehand-repro-6cdf https://github.com/Zhu-Qianyu/fyuwor.git fyuwor
source /home/qian/chenyuwen/fyuwor/stablehand/scripts/env_server.sh
```

**这里本来就是 fyuwor，只是还在 main：**

```bash
cd /home/qian/chenyuwen
git fetch origin cursor/stablehand-repro-6cdf
git checkout cursor/stablehand-repro-6cdf
source /home/qian/chenyuwen/stablehand/scripts/env_server.sh
```

确认文件在：

```bash
ls $REPO/scripts/env_server.sh
```

之后每个新终端：

```bash
source /home/qian/chenyuwen/stablehand/scripts/env_server.sh
# 若 clone 到了 fyuwor 子目录，改成：
# source /home/qian/chenyuwen/fyuwor/stablehand/scripts/env_server.sh
conda activate stablehand
```

目录会落成：

```
/home/qian/chenyuwen/                    # 项目
  stablehand/                            # 本复现包
  third_party/WiLoR
  third_party/Depth-Anything-3
  third_party/hot3d
/data/vla/datasets/                      # 数据盘
  mano/
  stablehand_weights/
  hot3d/
  arctic/
  stablehand_cache/hot3d|arctic/
  stablehand_outputs/
```

---

## 0. 路线

| 路线 | `/data/vla/datasets` 空闲 | 做什么 |
|---|---|---|
| A | 30 GB | 不下数据集，证明能训 |
| B（交实验） | **1 TB** | HOT3D Aria + ARCTIC ego |
| C | **12 TB+** | 现在不要做 |

L40S：`batch 16 + bf16`。DA3 滑窗 8 或 16，禁止 150 帧一次进卡。

先注册：MANO、SMPL-X、ARCTIC、HOT3D/Project Aria。

---

## 1. conda 环境

```bash
source /home/qian/chenyuwen/stablehand/scripts/env_server.sh
cd $REPO
bash scripts/setup_server.sh
conda activate stablehand
python -c "import torch,stablehand; print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1024**3,1),'GB')"
cp $REPO/configs/paths.server.example.yaml $REPO/configs/paths.yaml
```

应打印 `NVIDIA L40S` 和约 44 GB。

---

## 2. 路线 A（必须先过）

```bash
source /home/qian/chenyuwen/stablehand/scripts/env_server.sh
conda activate stablehand
cd $REPO
pytest -q
python scripts/run_dummy_pipeline.py --device cuda --work $SH_OUT/dummy
```

`$SH_OUT/dummy/dummy_report.json` 里 `"ok": true` 再往下。

---

## 3. 权重

```bash
source /home/qian/chenyuwen/stablehand/scripts/env_server.sh
conda activate stablehand

# MANO：从 mano.is.tue.mpg.de 下载后
cp MANO_LEFT.pkl MANO_RIGHT.pkl $SH_MANO/

# WiLoR
git clone --recursive https://github.com/rolpotamias/WiLoR.git $THIRD/WiLoR
mkdir -p $THIRD/WiLoR/mano_data
cp $SH_MANO/MANO_RIGHT.pkl $THIRD/WiLoR/mano_data/
curl -L "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt" \
  -o $SH_WEIGHTS/detector.pt
curl -L "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/wilor_final.ckpt" \
  -o $SH_WEIGHTS/wilor_final.ckpt

# DA3
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git $THIRD/Depth-Anything-3
cd $THIRD/Depth-Anything-3 && pip install -e .
# 慢则：export HF_ENDPOINT=https://hf-mirror.com
```

---

## 4. HOT3D

评测用 `$REPO/configs/splits/hot3d_hawor_val.txt` 的 27 条 Aria。不要 Quest，不要 `--data_types all`。  
27 条约 80–150 GB；其余有 GT 的训练 Aria 再加 300–600 GB。

```bash
source /home/qian/chenyuwen/stablehand/scripts/env_server.sh
conda activate stablehand
git clone https://github.com/facebookresearch/hot3d.git $THIRD/hot3d

# 把 Project Aria 的 Hot3DAria_download_urls.json 放到 $DATA/
cd $THIRD/hot3d/hot3d/data_downloader
VAL=$(tr '\n' ' ' < $REPO/configs/splits/hot3d_hawor_val.txt)
python dataset_downloader_base_main.py \
  -c $DATA/Hot3DAria_download_urls.json \
  -o $SH_HOT3D \
  --sequence_name $VAL \
  --data_types video_main_rgb,ground_truth,hand_data,mps_slam_trajectories,mps_slam_calibration
```

预处理后的 clip 放到：

```
$SH_CACHE/hot3d/*.npz
$SH_CACHE/hot3d/train.txt
$SH_CACHE/hot3d/val.txt
```

DA3 用 `window=16`（OOM 改 8）。先提 27 条 val，确认能读再提训练集。

---

## 5. 训练

```bash
source /home/qian/chenyuwen/stablehand/scripts/env_server.sh
conda activate stablehand
cd $REPO
tmux new -s sh

python -m stablehand.train.train_qn \
  --cache-dir $SH_CACHE/hot3d \
  --out-dir $SH_OUT/qn \
  --max-steps 20000 --batch-size 16 --device cuda

python -m stablehand.train.calibrate_sigma \
  --cache-dir $SH_CACHE/hot3d \
  --qn-ckpt $SH_OUT/qn/qn_best.pt \
  --out $SH_OUT/sigma.json

python -m stablehand.train.train_dit \
  --cache-dir $SH_CACHE/hot3d \
  --qn-ckpt $SH_OUT/qn/qn_best.pt \
  --sigma 24.95 4.32 \
  --out-dir $SH_OUT/dit_hot3d \
  --max-steps 30000 --batch-size 16 --bf16 --device cuda

python -m stablehand.eval.evaluate \
  --cache-dir $SH_CACHE/hot3d \
  --qn-ckpt $SH_OUT/qn/qn_best.pt \
  --dit-ckpt $SH_OUT/dit_hot3d/dit_best.pt \
  --sigma 24.95 4.32 \
  --split val \
  --out $SH_OUT/hot3d_metrics.json
```

`--sigma` 用 `sigma.json` 里标定出的两个数。L40S 上 DiT 约 10–16 小时。路线 B 的 HOT3D W-MPJPE 目标约 **61.5 mm**。

---

## 6. ARCTIC

只要 ego + `raw_seqs` + meta（80–150 GB），放到 `$SH_ARCTIC`。评 s05。QN 复用，DiT 另训：

```bash
python -m stablehand.train.train_dit \
  --cache-dir $SH_CACHE/arctic \
  --qn-ckpt $SH_OUT/qn/qn_best.pt \
  --sigma 24.95 4.32 \
  --out-dir $SH_OUT/dit_arctic \
  --max-steps 30000 --batch-size 16 --bf16 --device cuda
```

---

## 7. 不要做

不要下 Quest、ARCTIC 九路 2K、Ego-Exo4D 整包。不要在训练循环里现场跑 WiLoR/DA3。不要用 GT q 训 DiT 声称对齐主表。
