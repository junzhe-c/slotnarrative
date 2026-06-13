# Re-ID / Identity 管道审计结论

> 日期：2026-06-08  
> 范围：Memory Bank `instance_id_map` 修复、Stage2 可用性、re-ID 行为与误判模式  
> 相关产物：`outputs/uid_reid_inventory_audit.json`、`outputs/reid_deep_audit.json`、`outputs/reid_manual_review/`

---

## 1. 背景与问题

Stage3 inventory 原先使用 `vqa_model._build_object_index_map()`（per-slot 生命周期 uid），未接入 Memory Bank 的 clip 级 `slot_object_ids`，导致：

- 同一真实物体被拆成多个 uid（U 膨胀，Color 等视频 U=43+）
- 跨 slot re-ID 结果未反映到 inventory

**修复方案**：`memory_bank.py` 导出 `instance_id_map`；`vqa_model.encode_video()` 优先读取该字段。

---

## 2. Memory Bank 修复（`mem_object_id`）

### 2.1 根因

re-ID 恢复 oid 时读的是 `slot_object_ids[best_mem_idx]`，但该字段在 `p_exist=false` 时会被清为 `-1`，而 `mem_valid` 仍保留记忆 → 再现时 `restored_oid` 恒为 -1 → **每次 re-ID 都 mint 新 id**。

### 2.2 改动摘要

| 改动 | 说明 |
|------|------|
| `mem_object_id` | 在 memory entry 内持久保存 clip 级 oid |
| re-ID 恢复 | 从 `mem_object_id[best_mem_idx]` 读取，不依赖 `slot_object_ids` |
| frame-0 | 仅对 **visible** slot mint oid（不再对 exist-but-invisible mint） |
| `instance_id_map` | 仅 snapshot 可见 slot；`vqa_model` 对 `p_visible` mask 为 -1 |

### 2.3 修复前后 U/K 对比（9 代表视频）

| 指标 | 修复前 | 修复后 | 目标 |
|------|--------|--------|------|
| **mean U/K** | 4.95 | **0.67** | ~1.0 |
| reid uid 恢复率（同 slot 统计） | 1.9% | **70.8%** | 高 |
| still_visible uid 跳变 | 0% | 0% | 保持 |
| Color U | 57 | **5** | — |
| Location U | 92 | **11** | — |

逐视频 U/K：Motion 0.36、Spatial 1.18、Temporal 0.55、YesNo 0.64、Color 0.45、Object 0.64、Location 1.00、Number 0.55、Other 0.64。9/9 视频 U ≤ 16，未触发 inventory 裁剪。

**结论**：identity 管道修复有效，**可开 Stage3 重训**（需新 `output_dir`，如 `outputs/stage3_vqa_instanceid`）。

---

## 3. Stage2 是否可用

### 3.1 训练指标（`best.ckpt` epoch 19）

| 检查项 | 值 | 判定 |
|--------|-----|------|
| val/loss | 0.0794 | ✅ |
| val/loss_traj_pred | 0.117 | ✅ |
| val/contrast_acc | 0.933 | ✅ |
| val/loss_presence_pseudo | 0.105 | ✅ |
| re-ID 候选覆盖率 | 98.5% | ✅ |
| re-ID 候选接受率 | 95.2% | ✅ |

### 3.2 scene-cut 烟雾测试（50 视频）

| 指标 | vs `n_cuts` Pearson r |
|------|----------------------|
| re-ID events | **0.732** |
| reappear frames | **0.737** |
| unique U | 0.046（与 cut 无关，符合预期） |

分桶：low cut reid≈38 → high cut reid≈85。粗估 `reid ≈ 38 + 1.7 × n_cuts`（100 帧）。

### 3.3 结论

**Stage2 暂时可用，不必重训。** 改动在 Stage3 映射层；冻结 `outputs/stage2_real/checkpoints/best.ckpt` 即可。

已知局限：SA slot 偏碎、traj 在 cut 处区分度偏弱（Memory 已用 appearance-dominant re-ID 兜底）。

---

## 4. Re-ID 对齐的是什么（概念澄清）

```
slot k     = SA 每帧动态分配的 attention 通道（不是物体 ID）
object id  = Memory Bank 的 clip 级物体 id（inventory 应跟这个走）
```

re-ID **恢复的是 oid**，**不保证**前后落在同一 slot k。跨 slot 合并是刻意设计（同一物体被 SA 拆到不同 slot 时并成同一 oid）。

---

## 5. Re-ID 深度审计（9 视频，545 次 re-ID）

| 类型 | 数量 | 占比 | 含义 |
|------|------|------|------|
| 同 slot + 同 oid 恢复 | 357 | **65.5%** | 经典：slot k 消失后再现，拿回自己的 id |
| 同 slot + 换了 oid | 145 | **26.6%** | 跨 slot memory 匹配：从别的 slot 记忆拿回 oid |
| 低外观 re-ID（slot_cos < 0.5） | 59 | 10.8% | 外观变很大仍匹配 |
| 高外观却换 oid（slot_cos > 0.85） | 23 | 4.2% | 最可疑：同区域、换 id |

`analyze_uid_reid_inventory` 的 `reid_uid_restore_rate` 只统计**同 slot**前后 oid，故跨 slot 正确合并会被算作「失败」——偏低不代表 re-ID 无效。

---

## 6. 共现同 oid（merge 风险）

9 视频共 **1552** 对「同帧两 slot 共享 oid」：

| 指标 | 值 |
|------|-----|
| 质心距 > 0.3（归一化坐标） | **943 对（60.8%）** |
| Spatial 单视频远距对 | 79 对中 60 对（75.9%） |

**同帧远距共享 oid = 高置信误合并**：inventory 把两路不同区域特征混进同一 uid。

---

## 7. 人工抽查（`outputs/reid_manual_review/`）

脚本：`scripts/visualize_reid_suspicious_cases.py`  
索引：`outputs/reid_manual_review/REVIEW.md`

### 7.1 高外观换 oid（23 例，`slot_cos ≥ 0.85`）

**模式 A：同区域、换 id（非「认成另一物体」）**

- **Spatial `vzUeFzhVYLg` t=30 slot=5**：uid 10→8，cos=0.99；消失前与再现 attention 均在泳池左侧同一区域 → **id 管理 / 跨 memory 换 oid**，不是盯错物体。
- 类似案例见 `suspicious_swap/03_*`、`04_*`、`05_*`。

**模式 B：背景碎片 re-ID**

- **YesNo `1QIUV7WYKXg` t=24 slot=0**：uid 0→2，cos=0.95；前后均盯左侧黄色静态设施，非运动员 → **SA 背景 slot 被当物体**，高 cos 来自背景纹理。

### 7.2 共现同 oid 对比（27 帧样本）

**明确误合并（盯不同区域）**

| 案例 | 路径 | 观察 |
|------|------|------|
| Spatial t=64 uid=4 | `concurrent_same_oid/04_*` | slot 5→泳道水面；slot 6→跳台结构 |
| Color t=6 uid=2 | `concurrent_same_oid/13_*` | slot 0→冰场左侧；slot 1→冰场右侧（dist=0.76） |
| Temporal t=18 uid=5 | `concurrent_same_oid/07_*` | slot 1 vs 10 远距（dist=0.50） |

**近距 / 可能合理（碎片分担）**

| 案例 | 路径 | 观察 |
|------|------|------|
| YesNo t=24 uid=2 | `concurrent_same_oid/10_*` | slot 0/5 均偏左侧背景，dist=0.15 |

27 帧样本中 **LIKELY_MERGE_ERROR（dist>0.3）**：**20/27（74%）**。

### 7.3 建议优先查看的 5 张图

1. `concurrent_same_oid/04_Spatial_vzUeFzhVYLg_t64_uid4_s5s6/two_slot_compare.png`
2. `concurrent_same_oid/13_Color_T62XjoKbN8M_t6_uid2_s0s1/two_slot_compare.png`
3. `concurrent_same_oid/07_Temporal_X2toGKgWMpE_t18_uid5_s1s10/two_slot_compare.png`
4. `suspicious_swap/03_Spatial_vzUeFzhVYLg_t30_k5/reid_swap_context.png`
5. `suspicious_swap/12_YesNo_1QIUV7WYKXg_t24_k0/reid_swap_context.png`

---

## 8. 误判模式总结

| 现象 | 是否盯不同区域 | 性质 | 对 Stage3 影响 |
|------|----------------|------|----------------|
| 共现同 oid（远距 dist>0.3） | **是** | **误合并**（两物体→一 uid） | **高**：inventory 特征污染 |
| 共现同 oid（近距） | 常相邻背景 | SA 碎片 | 中 |
| 高外观换 oid | **否**，常同区域 | id 交换 / 跨 memory 合并 | 中：uid 时间线抖动 |
| 背景 slot re-ID | 同一静态区域 | SA 碎片非真实物体 | 中 |

**根因**：

1. re-ID 用全局 5 信号 + 贪心一对一，**无同帧空间排斥**
2. SA 冻结，slot 与真实物体不一一对应
3. 高 slot 向量 cos **不等于**同一真实物体（背景、碎片可很高）

---

## 9. 行动项

### 已完成

- [x] `mem_object_id` 持久化 + `instance_id_map` 导出
- [x] `vqa_model` 接入 Bank oid
- [x] uid 审计通过（U/K≈0.67）
- [x] scene-cut vs re-ID 相关性验证
- [x] 人工抽查可视化

### 建议下一步

| 优先级 | 动作 |
|--------|------|
| **P0** | 停旧 eval，**重训 Stage3**（`--output_dir outputs/stage3_vqa_instanceid`） |
| **P1** | 训后 ActivityNet 全量评测 |
| **P2**（若分数仍卡） | 加 **同帧同 oid 空间排斥**：可见 slot 质心距 > τ → 低分者 mint 新 oid |
| **P3** | 长期：改进 SA / patch bypass，减少背景碎片 |

### 不建议现在做

- 重训 Stage2（无可训 Memory 参数，训练路径未变）
- 仅调 `reid_threshold`（不能解决同帧远距 merge）

---

## 10. 复现命令

```bash
# uid / inventory 审计
python scripts/analyze_uid_reid_inventory.py \
  --stage3_checkpoint outputs/stage3_vqa_withoutlora/checkpoints/epoch02.ckpt \
  --selection_file outputs/viz_by_type/selection.json

# scene-cut vs re-ID（需自行跑 forward 脚本或见 outputs/stage2_reid_vs_scene_cut.json）

# 人工抽查可视化
python scripts/visualize_reid_suspicious_cases.py \
  --audit_file outputs/reid_deep_audit.json \
  --output_dir outputs/reid_manual_review

# Stage3 重训
bash train_stage3_vqa.sh --output_dir ./outputs/stage3_vqa_instanceid
```

---

## 11. 关键文件索引

| 用途 | 路径 |
|------|------|
| Memory Bank | `models/narrative/memory_bank.py` |
| object_index_map 接入 | `models/narrative/vqa_model.py` |
| uid 审计 | `scripts/analyze_uid_reid_inventory.py` |
| re-ID 深度审计 JSON | `outputs/reid_deep_audit.json` |
| 人工复查图 | `outputs/reid_manual_review/` |
| Stage3 配置 | `configs/stage3_vqa.yaml` |
| Stage2 ckpt | `outputs/stage2_real/checkpoints/best.ckpt` |

---

## 12. 一句话结论

**identity 修复已打通且 U/K 正常；Stage2 可用；re-ID 在恢复 clip 级 oid 上有效，但存在两类问题——（1）同帧远距 slot 被误并到同一 oid（对 inventory 伤害最大）；（2）同区域高外观却换 oid（id 交换/背景碎片）。当前可先重训 Stage3，若分数仍不足再上加同帧空间排斥后处理。**
