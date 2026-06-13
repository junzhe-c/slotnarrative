# ActivityNet-QA 诊断与改进方案

> 文档日期：2026-06-03  
> 当前 ActivityNet-QA 准确率：**43.61%**（epoch02，`outputs/eval_epoch2`）  
> 目标：**≥ 49.5%**

本文档汇总 SlotNarrative 三阶段 pipeline 的诊断结论、验证门禁结果，以及推荐的结构级改进方案。分析基于离线统计、子集 eval、Stage1/2/3 可视化与训练日志。

---

## 1. 验证方法论（Stage1 → Stage2 → Stage3 → Eval）

采用**顺序门禁**：前一阶段未通过，不应把问题归因于后续阶段。

| 阶段 | 检查内容 | 通过标准（建议） |
|------|----------|------------------|
| **Stage1** | slot 质量（frag / pos / dead / verdict） | `frag < 20%` PASS；`20–40%` WARN；`≥ 40%` **FAIL** |
| **Stage2** | traj 区分度、val loss、inventory 行为 | `contrast_acc` 0.75–0.99；高 cut 桶 Δ(cont−cut) > 低 cut 桶 |
| **Stage3** | 训练收敛、ckpt、（最好有）val | loss 下降；有 ActivityNet dev val |
| **Eval** | 推理 / judge / prompt | 仅在前三级无 **FAIL** 时作为主优化方向 |

自动化脚本：`scripts/validate_pipeline_stages.py`  
最新报告：`outputs/pipeline_validation/VALIDATION_REPORT.txt`

---

## 2. 已发现问题

### 2.1 端到端表现（Eval）

| 指标 | 数值 | 说明 |
|------|------|------|
| Overall acc | **43.61%** | epoch02 ckpt，8000 题 |
| epoch01 → epoch02 | 42.96% → 43.61% | train loss 降 ~30%，acc 仅 +0.65pt |
| Yes/No 准确率 | **57.9%** | 占测试集 26% |
| GT=no 的 Yes/No | **14.6%** | 模型 90% 以 "Yes" 开头 |
| Temporal / Spatial | **~20%** | 最弱题型 |
| Color / Object / Number | **~30%** | 细粒度 grounding 弱 |

**Smart prompt 实验**（`--answer_style smart`，1196 题子集）：

- Yes/No 准确率：58% → **67.5%**（GT=no：14% → 41%）
- **Overall 几乎不变**：0.4490 → 0.4498（123 题变好、122 题变差）
- 结论：eval prompt 不能作为主路径；问题在**表示 + 训练监督**，不在 judge 脚本

按题型贡献（子集）：Yes/No 改善被 Other / Motion / Spatial 下降抵消。

---

### 2.2 Stage1 — Slot 编码器（**未通过门禁**）

**使用 checkpoint**：`outputs/stage1_routeC_rescue/checkpoints/last.ckpt`（Stage2 实际加载此权重）

**30 视频离线诊断**（ActivityNet 测试集，`visualize_stage1_slot_grid.py --stats_only`）：

| 指标 | 测量值 | 门禁 |
|------|--------|------|
| **fragmented_slot_ratio** | **56.4%** | **FAIL**（≥ 40%） |
| **verdict** | **severe_fragmentation** | **FAIL** |
| positional_slot_ratio | 3.3% | PASS |
| dead_slot_ratio | 0% | PASS |

**对比 `best.ckpt`（10k）**：同 30 视频 **frag = 83.9%**，更差 → 不能靠换 ckpt 过关。

**结构性含义**：

- K=11 固定 slot + 竞争性 attention → 易形成**碎纹理块**，而非稳定物体实例
- 729 patch / 帧 → 11 slot，**第一级强压缩**
- Stage3 推理**不使用 decoder**，Stage1 重建质量与下游 QA 无结构耦合

---

### 2.3 Stage2 — 轨迹 / 记忆（建立在失败 Stage1 上）

**Checkpoint**：`outputs/stage2_real/checkpoints/best.ckpt`  
**Stage1 来源**：`stage1_routeC_rescue/checkpoints/last.ckpt`

| 检查项 | 结果 | 判定 |
|--------|------|------|
| best val/loss | 0.0794 | 收敛正常 |
| val contrast_acc | 0.9329 | 未饱和到 1.0 |
| 轨迹 bucket Δ(cont−cut) | low **0.019** → mid **0.039** → high **0.014** | **WARN**（高 cut 未更大，近坍缩） |
| 相邻帧 traj cosine | ~0.97–0.99 | 区分度弱 |

**结构性问题**：

1. **`object_index_map` 按 slot 追踪，非实例级跟踪**  
   - 每个 slot k 沿时间分配 uid → 碎 slot 被升格为「物体节点」
2. **Inventory 可视化**（`visualize_stage3_inventory.py`，3 视频）：  
   - 常见 **U≈10 个 clip object**，K=11 → **几乎 1 slot = 1 object**
3. **Presence / Memory 依赖 attention 伪标签** → 误差从 SA 级联到 uid → projector
4. **Traj 仅 64 维 + 因果卷积**，对 Temporal QA 提供的时序判别信息不足

---

### 2.4 Stage3 — Typed Token Projector + LLM

#### 训练过程（数值正常，不能证明结构 OK）

| Epoch | train loss | ActivityNet acc |
|-------|------------|-----------------|
| 0 | 1.632 | — |
| 1 | 1.398 | 42.96% |
| 2 | 1.149 | **43.61%** |

- Stage2 权重加载：567 visual keys ✓  
- 可训：projector ~27M + LoRA ~81M；**视觉栈全冻结**  
- **无 val 集**（`val_annotation: null`）→ 无法按 val 选 ckpt  
- 末 epoch LR 贴地（LoRA ~2e-7）→ 后期更新极小

#### 结构性问题（核心）

**信息流**：

```text
SigLIP 729 patches × 100 frames
  → Slot Attention (K=11)
  → obs(25d) + traj(64d) + Memory/re-ID
  → inventory (≤16 物体)
  → 144 LLM tokens（16 ID + 8×16 state）
  → Qwen2-7B（LoRA + projector）
```

| 问题 | 说明 | 主要影响题型 |
|------|------|--------------|
| **无 patch token** | LLM 永远看不到像素/区域级 SigLIP 特征 | Color, Spatial, Object, Number |
| **144 token 强压缩** | 729→11→144；LLaVA 类方法常用数百 patch token | 细粒度 VQA |
| **ID = 时间均值原型** | 单 token / 物体，丢空间布局与颜色 | Color, Spatial |
| **8 段时序池化** | 100 帧 ≈ 12 帧/段，段内 mean pool，丢顺序 | Temporal, Motion |
| **slot ≈ object** | inventory 把碎 slot 当物体 | 全部 |
| **视觉全冻结** | Stage3 无法改善 grounding，只能改语言头 | 全部 |
| **Projector 无 cross-attn** | 仅 MLP + type/object/segment embed，一次性注入 LM | 复杂推理 |

**实现细节**：

- 同帧多 slot 映射同一 uid 时，`obj_feats[t,idx]` **后者覆盖**（非聚合）
- `frag_filter`（mass×entropy）仅软降权，不修正 slot=object 抽象错误

---

### 2.5 训练数据分布（Stage3 次要因素，结构为主因）

| 项 | train_100k | ActivityNet eval |
|----|------------|------------------|
| 答案长度 | 均值 57 词 | 多为 1–3 词 |
| 答案 ≤3 词 | **0 条** | 绝大多数 |
| 含否定词答案 | ~10% | GT=no 时模型几乎不说 No |

此问题可通过 Stage3 重训缓解，但**不能替代** patch 旁路等结构改动。

---

## 3. 问题优先级总览

```mermaid
flowchart TB
  subgraph P0 [P0 结构瓶颈]
    A[无 patch token]
    B[碎 slot 被当物体]
  end
  subgraph P1 [P1 表示缺陷]
    C[traj 近坍缩]
    D[8 段时序过粗]
    E[Stage3 视觉冻结]
  end
  subgraph P2 [P2 训练/Eval]
    F[无 val / 长答案训练]
    G[Yes 偏置]
  end
  P0 --> ActivityNet弱
  P1 --> ActivityNet弱
  P2 --> ActivityNet弱
```

| 优先级 | 问题 | 是否仅靠重训 Stage3 解决 |
|--------|------|------------------------|
| **P0** | 无 patch 旁路，仅 144 object token | **否** |
| **P0** | Stage1 碎 slot → 错误 inventory | **否**（可部分软缓解） |
| P1 | traj 坍缩、8 段过粗 | 否 |
| P1 | 视觉全冻结 | 否（除非解冻或加可训连接器） |
| P2 | 训练答案风格 / Yes 偏置 | **部分可以** |
| P2 | 无 val、eval prompt | 部分可以 |

**结论**：在 Stage1 **FAIL** 且 Stage3 **结构不变** 时，仅重训 Stage3 预期仍 ~43–44%；要稳定冲 **49.5%** 需**结构改动**（至少 patch 旁路）。

---

## 4. 推荐解决方案

### 4.1 首选方案：Object + Patch 双通道（**最推荐**）

**思路**：保留现有 144 个 object token（叙事 / 粗时序），**新增**一条 patch 特征旁路进 LLM。

```text
现有：144 object tokens（16 ID + 8×16 state）     ← 保留
新增：64~128 patch tokens                         ← 新增
  来源：SigLIP patch 特征（跨帧采样/池化，非 729×100 全量）
  投影：轻量 MLP 或 1–2 层 cross-attn（可训）
  注入：与 object tokens 一并替换 <video> 占位
```

**推荐配置**：

| 项 | 建议值 |
|----|--------|
| object tokens | 144（不变） |
| patch tokens | **64**（起步）或 128 |
| 总 visual tokens | **~208** |
| 训练范围 | patch projector + 原 projector + LoRA |
| Stage1/2 | **冻结**（第一阶段不改） |
| 可选 | 解冻 `feature_adapter` 最后一层 |

**理由**：

- 改动量 **中等**，不必重训 Stage1/2
- 直接补 **P0**（LLM 看不见 patch）→ 对症 Color / Spatial / Object
- 保留 object-centric 设计主线，非推倒重来
- 可只在 Stage3 重训验证收益

**预期**：ActivityNet **+3~6pt** 有可能（视 patch 采样与训练而定）；Temporal 仍可能偏弱，需后续 Stage1/2 或加 keyframe token。

---

### 4.2 次选方案（按侵入性排序）

#### A. Stage3 重训 + 数据与验证（不改结构）

- 混合 **短答案** + **平衡 yes/no** 数据
- 训练 prompt 写入答案格式约束（与 eval 一致）
- 增加 ActivityNet **dev val**，`ModelCheckpoint(monitor="val/loss")`
- `min_lr_ratio` 提高到 **0.01**，避免末 epoch 冻住

**适用**：快速验证；**单独使用上限约 +1~3pt**，无法解决 patch 缺失。

#### B. 修正 inventory：slot → object 聚类

- 对 `(t,k)` slot 向量做跨 slot 聚类再赋 uid，缓解「11 碎块 = 11 物体」
- 同帧多 slot 同 uid 改为 **聚合** 而非覆盖

**适用**：与 4.1 可并行；不增加 patch 种类，对 Color/Spatial 帮助有限。

#### C. 增大时序分辨率

- `num_segments`：8 → **16**
- 或增加 **K 个 keyframe global token**

**适用**：主要改善 Temporal / Motion；不解决颜色、位置。

#### D. 解冻部分视觉 / 加可训 cross-attn

- 在 patch 旁路或 object token 前加 **1–2 层可训 cross-attn**
- 或解冻 `feature_adapter`

**适用**：4.1 收益不足时的第二步。

#### E. 重训 Stage1（长期）

- 按 `docs/STAGE1_SUMMARY.md` §7：`frag < 40%` 为门禁
- 配方：降 L_CL / L_SC 权重、缩短训练、按 frag% 选 ckpt
- 用 `best` 或按 diag 选步，**避免默认 last**

**适用**：从根本上改善 object token 质量；**周期长**，应与 4.1 并行规划。

---

### 4.3 不建议作为主路径

| 做法 | 原因 |
|------|------|
| 仅改 eval prompt（smart） | 子集已验证：Y/N ↑，总分 ≈ 不变 |
| 只加长 Stage3 epoch | 无 val，继续拟合长答案风格 |
| 全量改为纯 patch LLaVA 式 | 放弃 slot 叙事主线，改动最大 |
| 不验证 Stage1 直接堆 Stage3 | 上游表示错误，下游天花板明显 |

---

## 5. 推荐实施路线

### Phase 1（优先，1–2 周）

1. 实现 **144 object + 64 patch** 双通道（改 `TypedObjectTokenProjector` / `Stage3VQAModule` / `stage3_vqa.yaml`）
2. Stage3 重训：原 train_100k + **短答/平衡 Y-N 混合**（可选但建议）
3. 固定 **ActivityNet dev 500 题** 每 epoch 生成 + 粗 acc
4. 全量 ActivityNet eval + `scripts/analyze_anet_errors.py`

**成功标准**：Overall **≥ 49.5%**，Color/Spatial 明显提升。

### Phase 2（若 Phase 1 未达标）

1. patch token 增至 **128** 或加 **cross-attn projector**
2. inventory 聚类 + 同帧聚合 fix
3. `num_segments` 8 → 16

### Phase 3（中长期）

1. Stage1 重训至 `frag < 40%`（`validate_pipeline_stages.py` 门禁 PASS）
2. 在新 Stage1 上重训 Stage2，复验 traj bucket
3. 再跑 Stage3 + patch 旁路

---

## 6. 验证与产物索引

| 用途 | 路径 |
|------|------|
| 门禁验证脚本 | `scripts/validate_pipeline_stages.py` |
| 门禁报告 | `outputs/pipeline_validation/VALIDATION_REPORT.txt` |
| Stage1 30v 诊断 | `outputs/pipeline_validation/stage1/batch_summary.json` |
| Stage2 traj bucket | `outputs/stage2_traj_bucket_scan/bucket_summary.json` |
| Stage3 loss 曲线 | `outputs/stage3_diag/loss_curve.png` |
| Stage3 inventory 可视化 | `outputs/stage3_diag/` |
| Eval 按题型错误分析 | `scripts/analyze_anet_errors.py` |
| Eval 错误汇总图 | `outputs/eval_epoch2/error_analysis_summary.png` |
| Smart prompt 子集结果 | `outputs/eval_val_smart/anet.scored.summary.json` |
| Stage1 训练总结 | `docs/STAGE1_SUMMARY.md` |

---

## 7. 一句话总结

**问题**：729 patch 被压成 144 个 object token 且 LLM 无 patch 旁路；Stage1 碎 slot 被当物体；Stage3 视觉冻结——结构上不适合 ActivityNet 细粒度短答 VQA。

**方案**：**首选「144 object + 64 patch」双通道 + Stage3 重训**；中长期并行 Stage1 降 frag 与 Stage2 traj 改进。

---

*文档随实验更新；下一版可在 Phase 1 实现后补充 config 字段与 patch 采样具体设计。*
