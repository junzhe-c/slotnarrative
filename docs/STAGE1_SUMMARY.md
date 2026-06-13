# Stage 1 训练总结（SlotNarrative / ActivityNet + SigLIP）

本文档汇总 Stage 1 全部实验结论、诊断方法、最终配方与 **进入 Stage 2 的约定**。  
消融实验的精简数字记录见同目录 [`STAGE1_ABLATIONS_RECORD.md`](STAGE1_ABLATIONS_RECORD.md)。

---

## 1. 任务与模型

| 项 | 设置 |
|---|---|
| 数据 | ActivityNet 真实视频，`chunk_size=8`，`image_size=384` |
| 视觉编码 | SigLIP 冻结，`num_patches=729` |
| Slot | K=11，`slot_dim=256`，SA 3 iter |
| 解码 | DINOSAUR，`L_rec` MSE 重建 SigLIP 特征 |
| 辅助 loss | SRL：`L_reg`（冗余 slot 推 uniform）+ `L_CL`（ENC/DEC 一致性）；SlotContrast `L_SC` |
| 场景切换 | `scene_cut` HSV Bhattacharyya，`threshold=0.35`，对比 loss 过滤 cut 对 |

---

## 2. 我们遇到的问题（现象 → 机制）

### 2.1 位置化 collapse（positional）

- **现象**：每个 slot 钉在固定空间块，像九宫格，而不是跟物体走。
- **主因**：**`L_reg`（SlotRedundancyLoss）** 单独开启时极强。B2（10k，仅 L_reg）val `pos%` 升至 **~91%**。
- **次要因素**：纯 `L_rec` 训练过久也会漂移（Route C 在 12.5k–15k 纯 recon 阶段 `obs pos%` 从 6%→32%）。

### 2.2 碎片化（fragmented tiles）

- **现象**：slot mask 碎成许多不相连小块，按 SigLIP 纹理/语义聚类，不像完整 object。
- **主因**：**`L_CL` 权重过大、训练过久**（Route C 在 L_CL 全开后 `loss_rec` 上升、dead% 最高到 25.7%）。
- **辅助因素**：**`L_SC` 过早 + `contrast_acc≈1.0`**，对比任务被捷径解掉，slot 学「好分的块」而非物体实例。
- **诊断盲区**：仅看 `centroid_std` 会误判——碎片在帧间跳跃仍可能 `dynamic%` 很高。需同时看 **`frag%`（conc + disp）**。

### 2.3 `L_SC` 与 `batch_contrast`

- B4（10k，仅 L_SC，`batch_contrast=false`）：**step 500 起 `contrast_acc=1.0`**，val `pos%` ~33%，属空间网格捷径。
- `batch_contrast=true` 在实现上**不跨 rank all_gather**，只在单卡 batch 内合并 slot 做负样本；仍可能 acc≈1，需靠权重与启动时机控制。

### 2.4 架构消融（A1–A4）结论

- **A1**（5k 纯 L_rec）：健康基线，`partially_object_centric`，**collapse 主要来自 loss 配方而非 SA/decoder 必坏**。
- A2（decoder pos_embed 缩小）、A3（K=7）、A4（组合）：未单独跑完 batch diag；优先级低于 loss 消融。

---

## 3. 诊断指标（训练内 + 离线）

### 3.1 训练内（`train.log`，每 `val_check_interval`）

| 字段 | 含义 | 参考 |
|---|---|---|
| `pos%` | `centroid_std < 0.03` 的 slot 比例 | 高 → 位置化 |
| `dyn%` | `centroid_std ≥ 0.07` | 单独看易误导 |
| `conc` | top 3% patch 质量占比 | 物体样通常 >0.4 |
| `disp` | 空间二阶矩 | 均匀约 0.17；碎片常 0.06–0.15 |
| `frag%` | `conc<0.4` 且 `disp>0.06` | **碎片主指标** |
| `dead%`（seg） | 竞争注意力下几乎无质量的 slot | Route C 失败时可达 25%+ |
| `contrast_acc` | L_SC InfoNCE 准确率 | 长期 ≈1.0 → 捷径 |

### 3.2 离线

`scripts/visualize_stage1_slot_grid.py --stats_only` → `batch_summary.txt`（50 video）。

---

## 4. 消融实验结论（精简）

完整表格见 [`STAGE1_ABLATIONS_RECORD.md`](STAGE1_ABLATIONS_RECORD.md)。

| 实验 | 步数 | Loss | 结论 |
|---|---:|---|---|
| 原 100k 全配方 | 100k | rec+reg+CL+SC | `pos≈20%`，`unclear_mixed` |
| **A1** | 5k | 纯 L_rec | **健康基线**，`partially_object_centric` |
| **B2** | ~4k | 仅 L_reg | **严重位置化**，`pos≈91%` |
| **B3** | 10k | 仅 L_CL (0.02) | 中期 spike 后恢复，`partially_object_centric` |
| **B4** | ~6k | 仅 L_SC | `contrast_acc=1.0`，`pos≈33%`，捷径 |
| Route C | 42.5k | 无 L_reg，延迟 L_CL，L_SC@60k | 碎片瓷砖、loss 上升、dead 25.7% |
| **Rescue（最终）** | **50k** | 见下节 | 无 dead；`frag≈50%`；未达 object-centric |

---

## 5. 最终训练：Route C Rescue（50k，从头训）

### 5.1 实际使用的配置

配置文件：`configs/slotnarrative_stage1.yaml`

| 阶段 | step | 激活 loss |
|---|---:|---|
| LR warmup | 0–1500 | — |
| L_reg | 0–5000 | `reg_phase_weight=0.3`，`reg_weight=0.05`，`reg_k=5` |
| L_SC | 1500–50000 | `weight=0.05`，`warmup=1500`，`batch_contrast=true` |
| 空档 | 5000–10000 | 仅 L_rec + L_SC（SRL 无） |
| L_CL | 10000–50000 | `cl_weight=0.05`，`warmup=1000` |

其他：`max_steps=50000`，`lr=1.5e-4`，`scheduler.warmup_steps=1500`，`val_check_interval=2500`，`milestones_enabled=false`。

### 5.2 训练曲线要点

| step | 事件 | val loss_rec | val obs: pos / dyn / frag | 备注 |
|---:|---|---:|---|---|
| 2500 | L_SC 爬坡中 | 2.01 | 71% / 5% / **91%** | 早期极碎 |
| 5000 | L_reg 结束 | 1.90 | 57% / 7% / 91% | |
| 7500 | — | 1.86 | 28% / 25% / 84% | 明显改善 |
| **10000** | L_CL 前 | **1.86** | 28% / 29% / 77% | **val/loss 最优** |
| 11000 | L_CL 开启 | — | — | 总 loss≈2.14，`loss_srl≈6.7` |
| 30000 | — | 1.81 | 25% / 34% / **50%** | frag 平台 |
| **50000** | 结束 | 1.82 | 24% / 37% / **49%** | 终点 |

全程：`contrast_acc ≈ 0.999–1.000`，`dead% = 0%`。

### 5.3 Checkpoint

| 文件 | step | val/loss | 说明 |
|---|---:|---:|---|
| `best.ckpt` | 10000 | **1.8628** | 监控最优（L_CL 开启前） |
| **`last.ckpt`** | **50000** | 2.1449 | **你选用进 Stage 2 的权重** |

路径：

```
outputs/stage1_routeC_rescue/checkpoints/last.ckpt
outputs/stage1_routeC_rescue/checkpoints/best.ckpt
outputs/stage1_routeC_rescue/train.log
```

### 5.4 50 video 离线诊断（`last.ckpt`）

| 指标 | attention |
|---|---:|
| positional | 3.3% |
| dynamic | 80.5% |
| **fragmented** | **56.5%** |
| dead | 0.0% |
| verdict | **severe_fragmentation** |

`best.ckpt` 与 `last.ckpt` 在 10 video 子集上 frag 均约 **50%**（视觉仍偏碎，但无 dead、无严重网格位置化）。

### 5.5 与 Route C 失败 run 对比

| | Route C @42.5k | Rescue @50k (last) |
|---|---|---|
| loss_rec (val) | 上升 / ~2.36 | ~1.82 |
| dead% | 最高 **25.7%** | **0%** |
| 视觉 | 碎瓷砖、loss 恶化 | 仍碎但可控 |
| L_reg | 已剔除 | 0–5k 弱 L_reg |

---

## 6. 最终决策（Stage 2 入口）

### 6.1 你的选择

- **Checkpoint**：`outputs/stage1_routeC_rescue/checkpoints/last.ckpt`（50k，非 `best.ckpt`）。
- **理由（实验侧）**：后期 `frag%` 从 91% 降到 ~49%，`pos%` ~24%，无 dead slot；愿意用更长训练换更充分的 L_CL+L_SC 阶段。

### 6.2 已知风险（进 Stage 2 前心里有数）

1. **`contrast_acc≈1`**：时序对比可能未学到难负样本，Stage 2 的 slot 身份约束可能偏弱。
2. **`frag%≈50%`**：约一半 slot 仍呈碎片分布；叙事/grounding 可能受纹理块干扰。
3. **`best` vs `last`**：val loss 最优在 10k（L_CL 前），50k 的 `loss_rec` 略差于 10k val，但 train `loss_rec` 更低——存在轻度过拟合/辅助 loss 主导。

### 6.3 Stage 2 加载示例

```bash
# 权重路径（按你 Stage 2 脚本的参数名调整）
STAGE1_CKPT=outputs/stage1_routeC_rescue/checkpoints/last.ckpt
STAGE1_CFG=configs/stage1_routeC_rescue.yaml
```

模型结构以 `stage1_routeC_rescue.yaml` 的 `model:` 段为准（K=11、SigLIP、DINOSAUR decoder 等）。

---

## 7. 若将来重训 Stage 1（经验配方，非本次执行）

基于消融，更保守的配方方向（供参考）：

| 项 | 建议 |
|---|---|
| L_reg | `reg_end` 缩短；`phase×weight` ≤ 0.015；`reg_k=3` |
| L_CL | `cl_weight` **0.005–0.01**；`cl_start` ≥ 10k |
| L_SC | `start` ≥ 10k–15k；`weight` **0.01–0.02**；盯 `contrast_acc` |
| 总步数 | 15k–20k 可能足够（本次 10k 后 val 平台） |
| 选用 ckpt | 优先 `best.ckpt` 或按 `frag%` 选步，而非默认 `last` |

---

## 8. 相关脚本与配置

| 用途 | 路径 |
|---|---|
| 训练 | `scripts/train_slotnarrative_stage1.py` |
| 启动 rescue | `bash scripts/run_stage1_ablation.sh ROUTEC_RESCUE` |
| 可视化 / 统计 | `scripts/visualize_stage1_slot_grid.py` |
| 消融对比（需各 run 的 diag 存在） | `scripts/compare_ablations.py` |
| **最终配置** | `configs/stage1_routeC_rescue.yaml` |

---

## 9. 文档与产物清理说明

- 消融 run 的 checkpoint、tensorboard、中间可视化目录已删除，仅保留本文档 + [`STAGE1_ABLATIONS_RECORD.md`](STAGE1_ABLATIONS_RECORD.md) 中的文字记录。
- **保留产物**：`outputs/stage1_routeC_rescue/checkpoints/{last,best}.ckpt`、`train.log`。
- 旧版分散文档（`STAGE1_ROUTE_C*.md`、`STAGE1_LOSS_VERIFICATION.md` 等）已合并至本文档并删除。
