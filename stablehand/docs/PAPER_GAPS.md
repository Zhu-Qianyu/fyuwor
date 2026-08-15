# 论文未写死的实现缺口

主手册见 `../README.md` §12。这里只列代码里的默认值，方便你改实验。

| 缺口 | 本复现默认 | 依据 |
|---|---|---|
| HOT3D 测试 clip 列表 | HaWoR 27 条 Aria + 非重叠 150 帧 | 官方 test GT 不公开；FULL244 未发布 |
| QN / DiT 总 step | 20000 / 30000 + val 早停 | 只写了 6–8 H100-h 和 warmup 1000 |
| DA3 变体 | `DA3NESTED-GIANT-LARGE` | 17 s/clip、要米制尺度和位姿 |
| \(s_t\) 3072 | cam token 1536 ∥ pooled patch 1536 | Giant `embed_dim=1536` |
| DA3 滑窗 | 16 帧 | 150 帧一次进 Giant 会爆显存 |
| DiT 条件 token | 每帧 scene / cam / z_L / z_R | 「bundle \(c_t\)」 |
| QN 双手 | 共享权重各跑一遍 | 「shares weights between the two hands」 |
| MANO \(\beta\) | 不进 54 维状态；解关节用各自 \(\beta\) | 状态定义无 \(\beta\) |
| WiLoR 检测阈 | 官方 demo 默认 | 未给出 |
| 评测尺度 | 指标内相似变换，不再乘 k=0.886 | k 只出现在附录图注 |
