# Stage 1 消融实验记录（仅文字）

> 原始 `outputs/stage1_*` 消融目录与 checkpoint 已删除；本文件为保留的唯一数字记录。  
> 完整分析与 Stage 2 约定见 [`STAGE1_SUMMARY.md`](STAGE1_SUMMARY.md)。

---

## 判定标准（与代码一致）

| 指标 | 阈值 |
|---|---|
| positional | per-(video,slot) `centroid_std < 0.03` |
| dynamic | `centroid_std ≥ 0.07` |
| fragmented | `mass_conc`（top 3% patches）`< 0.40` 且 `spatial_disp > 0.06` |
| dead | seg：`mean_mass < 0.05 × per-video median mass` |

离线：50 videos，`scripts/visualize_stage1_slot_grid.py --stats_only`。  
训练内：val 每 1k–2.5k step，`train.log` 中 `diag_obs` / `diag_seg`。

---

## A 组：架构（5k，纯 L_rec）

| Tag | 改动 | step | pos% | dyn% | frag% | dead% | verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **A1** | baseline | 5k | 1.8 | 83.8 | — | 0.0 | partially_object_centric |
| A2 | decoder `pos_embed` 缩小 + layers=2 | 5k | — | — | — | — | 未留存 batch_summary |
| A3 | K=7 | 5k | — | — | — | — | 未留存 batch_summary |
| A4 | A2+A3 | 5k | — | — | — | — | 未留存 batch_summary |

**结论**：A1 健康 → 问题主因在 loss / 训练时长，非架构必坏。

---

## B 组：Loss 隔离（相对 A1）

| Tag | step | Loss 配置 | pos% | dyn% | frag% | dead% | 其他 | verdict |
|---|---:|---|---:|---:|---:|---:|---|---|
| B1 | 30k | 纯 L_rec | — | — | — | — | 未跑或未留存 | — |
| **B2** | 10k（log 至 ~4k） | L_recon + **L_reg** 全程 | **91.3** | 1.3 | — | 3.5 | `srl_weight_eff=1.0` | **严重位置化** |
| **B3** | 10k | L_recon + **L_CL** 0.02，1k warmup | **0.0** | 94.2 | — | 0.0 | step 2k val pos **90.9%** 后恢复 | partially_object_centric |
| **B4** | ~6k（log） | L_recon + **L_SC** 0.1，无 batch_contrast | **33.4** | 24.5 | — | 0.0 | **contrast_acc=1.0** @500 step | 捷径 / 中度位置化 |

**结论**：

- **L_reg 是位置化主因**（B2）。
- **L_CL 可恢复**但有过冲（B3 瞬态 collapse）。
- **L_SC 易饱和**（B4 acc=1.0），需 `batch_contrast` + 降权 + 推迟。

---

## 全配方 run

### 原 PhaseB / 100k 配方（早期）

| 来源 | step | pos% | dyn% | verdict |
|---|---:|---:|---:|---|
| `stage1_slot_grid_batch` / 100k ckpt | 100k | 20.4 | 13.5 | unclear_mixed |

### Route C（100k，无 L_reg，L_CL@20k，L_SC@60k batch_contrast）

| step | val obs pos% | dyn% | dead% | 备注 |
|---:|---:|---:|---:|---|
| 12.5k | 27.8 | 20.4 | 0.1 | 纯 recon 已漂移 |
| 22.5k | 11.8 | 31.2 | 0.8 | L_CL ramp，**loss_rec 最低** |
| 37.5k | 9.2 | 68.5 | **25.7** | 碎片化 + dead 爆发 |
| 42.5k | 0.1 | 97.4 | 6.2 | 训练失败态 |

**结论**：去掉 L_reg 仍会因 L_CL 过长 + 高 LR 导致碎片与 dead；100k 不必要。

### Route C Rescue（50k，最终 run）

**配置**：`configs/stage1_routeC_rescue.yaml`（实际执行版）

- L_reg：0–5k，`phase=0.3`，`weight=0.05`，`k=5`
- L_SC：1.5k–50k，`w=0.05`，`batch_contrast=true`
- L_CL：10k–50k，`w=0.05`
- lr=1.5e-4，warmup=1500

| 检查点 | step | val/loss | val obs pos / dyn / frag | 50v batch frag | verdict |
|---|---:|---:|---|---:|---|
| best.ckpt | 10000 | 1.8628 | 28 / 29 / 77 | ~50% (10v) | val 最优 |
| **last.ckpt** | **50000** | 2.1449 | 24 / 37 / **49** | **56.5%** | **进 Stage 2** |

训练全程：`contrast_acc ≈ 1.0`，`dead% = 0%`。

---

## 对比一览（attention，有数的 run）

| Run | pos% ↓好 | dyn% | frag% ↓好 | dead% ↓好 |
|---|---:|---:|---:|---:|
| A1 @5k | 1.8 | 83.8 | — | 0 |
| B2 @4k | **91** | 1 | — | 3.5 |
| B3 @10k | 0 | 94 | — | 0 |
| B4 @6k | 33 | 25 | — | 0 |
| Rescue last @50k | 3.3* | 80.5* | **56.5** | 0 |

\*batch 50v 上 `dyn%` 高因碎片质心跳动，与 val 的 37% 不完全一致；**以 frag% 为准**。

---

## 删除记录（2026-05-29）

已删除目录（仅留文字本文件）：

- `outputs/stage1_ablation_a1`, `a2`
- `outputs/stage1_verify_b2`, `b3`, `b4`
- `outputs/stage1_routeC`
- `outputs/stage1_{c,c_before_lcl,diag,diag_100,slot_*,new,best,last,8chunk*}`
- 各 run 下 `diag/`、`csv_logs/`、`tensorboard/`、中间 png

**保留**：

- `outputs/stage1_routeC_rescue/checkpoints/last.ckpt`
- `outputs/stage1_routeC_rescue/checkpoints/best.ckpt`
- `outputs/stage1_routeC_rescue/train.log`
- `configs/stage1_ablation_*.yaml`, `configs/stage1_verify_*.yaml`, `configs/stage1_routeC*.yaml`（配置 yaml 仍保留便于复现）
