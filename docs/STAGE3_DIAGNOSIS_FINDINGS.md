# Stage3 诊断发现与问题总结

> 基于 `stage3_vqa_withoutlora` epoch02、ActivityNet-QA 评测、slot/inventory 可视化及 uid/re-ID 定量审计。  
> 日期：2026-06-08

---

## 1. 当前结果概览

| 实验 | ActivityNet Acc | 备注 |
|------|---------------|------|
| Stage3 + LoRA（`stage3_vqa` epoch02） | **43.61%** | 主 baseline |
| Stage3 冻结 LLM（`stage3_vqa_withoutlora` epoch02） | ~43–44%（评测进行中/接近） | 与 LoRA 版差距极小 |
| Stage3 + patch bypass dual | 42.23% | 负收益 -1.39pt |
| Slot-VLM 参考 | **48.3%** | 同 VI-100K、冻 LLM、3 epoch |

**结论**：调 Stage3 超参（LoRA on/off）不是主瓶颈；差距主要在视觉→inventory 管道与数据分布。

---

## 2. 评测侧观察

### 2.1 天气类（type=8 Other）

- 问题：`what weather is it in the video`，GT 多为 `sunny`
- 典型错误：`The video does not provide any information about the weather.`
- 典型正确：`The video shows a sunny day with clear blue skies...`

| 案例 | 视频 | GT | 预测 |
|------|------|-----|------|
| ✅ | `lUil9HfTzJ0` | sunny | sunny day, clear blue skies |
| ❌ | `Jix3poZOeZA` | sunny | does not provide any information |

同一问题、同一 checkpoint：部分答对、大量拒答 → **不是单点 bug，是视觉 grounding 不稳定 + Qwen 拒答先验**。

原始帧检查：`Jix3poZOeZA` 画面上半部亮度高、蓝色通道占比 ~42–46%，**像素上有晴天线索**，模型仍拒答。

### 2.2 计数类（type=7 Number）

- 问题：`how many ...`，GT 约 **51% 为 `1`**
- 数字完全匹配（partial eval ~305 题）：**~22%**
- 差 1：**~56%**（系统性 **overcount**）
- GT=1 时 pred=2/3 极常见

| 案例 | 视频 | GT | 预测 |
|------|------|-----|------|
| ✅ | `sfbgZOHLkII` | 2 | two people riding camels |
| ❌ | `V90CMuokf0c` | 1 | two people in black |

### 2.3 Prompt 后缀

- `Answer the question using a single word or a short phrase.` 定义在 `scripts/eval_videollava_qa.py`
- `ActivityNet.sh` **未传** `--answer_style`，默认 `none`，**当前评测未加此后缀**

---

## 3. 视觉→Inventory 管道诊断

### 3.1 设计意图（代码逻辑）

```
Memory Bank (re-ID / new_object)
    → object_index_map (B, T, K)  每个 (t,k) 分配 clip-level uid
    → inventory S：收集全部 U 个 unique uid
        若 U ≤ max_objects(16)：全部保留
        若 U > 16：按 importance 裁到 top-16
    → projector → 144 object token → 冻结 LLM
```

**Inventory 裁剪逻辑经验证：实现正确**（9/9 代表视频 policy_ok）。

### 3.2 UID 是什么（关键概念）

`object_index_map` 中的 **uid 不是 Memory Bank 的全局 instance id**，而是：

> **每个 SA slot k 的生命周期计数器** — slot 首次可见分配 uid；消失后再现尽量沿用该 slot 的 uid；`new_object_event` 或 scene-cut 外观断裂时 mint 新 uid。

Memory Bank 内部维护 `slot_object_ids`（支持跨 slot re-ID），但 **`object_index_map` 未使用此字段**。

### 3.3 UID 准确性

| 维度 | 结论 |
|------|------|
| 同一 slot、连续可见 | **稳定**，uid 跳变率 **0%**（9 视频） |
| clip 级「每个真实物体一个 uid」 | **不准**，U/K 均值 **~2.0**，极端 **~3.9**（Color U=**43**） |

**UID 膨胀来源**（与 SA 无关，是 `object_index_map` 规则）：

1. **t=0**：每个可见 slot 各得一个 uid（起步最多 11 个）
2. **消失→再现 + `new_object_event`**：mint 新 uid（合理）
3. **scene-cut 后仍可见 + slot 外观 cosine < 0.5**：mint 新 uid（Color 视频 **33 次**）

**典型案例 Spatial `vzUeFzhVYLg`**：slot 5 先后承载 uid 2, 6, 7, 9, 10, 11, 14（7 个），`1_object_index_map.png` 可见。

### 3.4 Re-ID 效果

| 维度 | 结论 |
|------|------|
| 同一 slot、消失→再现 | **有效**：再现帧 ~86% 触发 `reid_event`；re-ID 后 uid 与消失前一致 **100%** |
| `new_object` 后 fresh uid | **100%** 分配新 uid（符合设计） |
| 跨 slot 同一 instance | **未打通**：Bank 恢复 `slot_object_ids`，但 `object_index_map` 仍用 `slot_uid[k]` |

### 3.5 Inventory 中 slot 特征质量

（评估「存入 S 的 slot 向量」，不讨论 SA 架构本身）

| 指标 | 9 视频均值 | 好例 Spatial | 差例 Motion |
|------|-----------|-------------|-------------|
| uid 首尾 slot 向量 cosine | **0.50** | **0.82** | **0.34** |
| 首次激活 mass_concentration | **0.41** | u0: 0.91 | 多 uid < 0.35 |
| 每 uid 占用 slot 数 | **1.0** | 1 | 1 |

- 高 importance uid：特征较 coherent，inventory 存得相对靠谱
- 大量短寿命 uid（visible 1–7 帧）：coherence < 0.5，进 S 的是噪声

### 3.6 可视化脚本与训练不一致（重要）

`scripts/visualize_stage3_inventory.py` 调用 `encode_video(frames)` **未传 `scene_cut_mask`**，而训练/评测均带 scene_cut。

| 视频 | 无可视化 scene_cut | 有 scene_cut（审计） |
|------|-------------------|---------------------|
| Color `T62XjoKbN8M` | U=14 | **U=43** |
| Location `zYjLA99koBk` | U=13 | **U=34** |

早期 `outputs/viz_by_type/` 图 **低估了 uid 膨胀**；后续验证应统一带 scene_cut。

---

## 4. 分题型可视化摘要（9 类各 1 视频）

输出目录：`outputs/viz_by_type/`

| Type | 视频 | U/\|S\| | 碎 slot% | Slot 复用 | 主要问题 |
|------|------|---------|----------|-----------|----------|
| Motion | `4LoAbHdHWqM` | 10/10 | 64% | 0 | 10 个 object，动作题只需少数主体 |
| Spatial | `vzUeFzhVYLg` | 15/15 | 36% | slot5→7 uid | **uid 膨胀最严重** |
| Temporal | `X2toGKgWMpE` | 11/11 | 64% | 1 | slot 复用导致 uid 切换 |
| YesNo | `1QIUV7WYKXg` | 12/12 | 45% | 2 | — |
| Color | `T62XjoKbN8M` | 14→**43*** | 55% | 4 | scene-cut 大量 mint uid |
| Object | `A9VCuZ53ObQ` | 9/9 | 55% | 1 | 相对最干净 |
| Location | `zYjLA99koBk` | 13→**34*** | 82% | 1 | 碎 slot 最多 |
| Number | `s6fEIuHPJ4Y` | 10/10 | 55% | 0 | GT=2 运动员，inventory 10 uid |
| Other | `chmegNbBTNc` | 10/10 | 64% | 0 | day/night，无场景 token |

\*带 scene_cut 审计后的 U。

**9/9 视频均未触发 importance 裁剪**（旧可视化下 U≤16）；带 scene_cut 后 Color/Location/Other 会超 16 并触发裁剪。

---

## 5. QA 案例可视化（4 视频）

输出目录：`outputs/viz_qa_cases/`

| 案例 | 视频 | 问题 | 视觉管道解读 |
|------|------|------|-------------|
| 天气 ✅ | `lUil9HfTzJ0` | sunny | 部分 slot 覆盖天空/水面 |
| 天气 ❌ | `Jix3poZOeZA` | sunny | 10 个前景 uid，slot 盯动作非场景 |
| 计数 ✅ | `sfbgZOHLkII` | 2 camels | 碰巧 2 个高 importance uid |
| 计数 ❌ | `V90CMuokf0c` | 1 in black | t0 两个并列 importance≈100 的 uid → pred=2 |

---

## 6. 训练问题归因

### 6.1 问题不在哪（已基本排除）

- Stage3 lr / epoch / LoRA：**epoch1→2 loss↓30%，acc 仅 +0.65pt**；冻 LLM 与 LoRA 差距极小
- patch bypass 当前配方：dual **-1.39pt**
- Inventory 裁剪代码：逻辑正确
- 同 slot 内 re-ID：有效

### 6.2 问题在哪（按优先级）

```
P0  冻结管道（Stage2 + object_index_map + inventory）     ~60%
    → 碎/膨胀 uid 送入 LLM；Stage3 projector 无法梯度修正

P1  训练数据分布（VI-100K vs ActivityNet）                ~25%
    → 长描述 vs 短答；yes:no≈28:1 vs 评测均衡；几乎无计数短答

P2  表示能力（无有效全局场景/空间 token）                  ~10%
    → 天气、颜色、空间弱；patch 当前配方无效

P3  Stage3 超参（LoRA、lr、epoch）                        ~5%
```

### 6.3 Stage3 训练实际在学什么

| 项目 | 当前设置 |
|------|----------|
| 可训练 | projector **27M** |
| 冻结 | SigLIP、SA、Decoder、Memory Bank、**LLM** |
| 数据 | `train_100k.json`（VI-100K 过滤版，99,288 条） |
| 损失 | 对 **长答案** 的 LM loss |
| 输入 | 144 object token（来自上述管道） |

**Stage3 没有梯度路径**去修 uid 规则、re-ID 映射、SA 权重——这些全冻结。

### 6.4 训练数据分布（ActivityNet 相关）

**train_100k.json**（启发式）：

- yes ~9.7%，no ~0.34%，长描述 ~90%
- Yes:No ≈ **28:1**
- 几乎无 ≤3 词短答

**ActivityNet test**（官方 type）：

- Yes/No ~26%，yes:no ≈ 1.11:1
- Number type：大量 how many，GT 一半以上为 `1`

---

## 7. 根因链条（因果图）

```
Stage1/2 冻结 slot 表示
        ↓
Memory Bank re-ID（slot 内有效，未接入 clip uid）
        ↓
object_index_map（slot 生命周期 uid，scene-cut 膨胀）
        ↓
inventory S（U 个碎 uid 全进 S 或裁到 16）
        ↓
projector（只对 VI-100K 长答监督）
        ↓
冻结 Qwen（叙述/拒答先验，不擅长单词短答）
        ↓
ActivityNet 低分：计数 overcount、天气拒答、yes-bias
```

---

## 8. 建议修复顺序

| 优先级 | 动作 | 预期收益 |
|--------|------|----------|
| **1** | `object_index_map` 改用 Memory Bank `slot_object_ids` | 减少碎 uid，打通跨 slot re-ID |
| **2** | 收紧 scene-cut mint 条件（sim 阈值 / 策略） | 抑制 Color 类 U=43 |
| **3** | inventory 准入：`visible_frames` / coherence 下限 | 过滤短寿命噪声 uid |
| **4** | 修可视化/评测一致带 `scene_cut_mask` | 诊断可信 |
| **5** | （可选）ActivityNet train 短答小混合 | 补计数/yes-no |
| **6** | （结构）有效全局场景 token / patch 旁路重设计 | 天气、颜色、空间 |
| **低** | 继续只调 Stage3 lr/LoRA/epoch | +0~1pt |

---

## 9. 关键文件与复现

| 用途 | 路径 |
|------|------|
| Stage3 配置 | `configs/stage3_vqa.yaml` |
| object_index_map | `models/narrative/vqa_model.py` → `_build_object_index_map` |
| inventory 构建 | `models/narrative/typed_token_projector.py` → `_build_inventory` |
| Memory Bank re-ID | `models/narrative/memory_bank.py` |
| 评测脚本 | `scripts/eval_videollava_qa.py`，`ActivityNet.sh` |
| 分题型可视化 | `scripts/visualize_anet_types_inventory.py` |
| uid/re-ID 审计 | `scripts/analyze_uid_reid_inventory.py` |
| 评测结果 | `outputs/eval_epoch2_withoutlora/` |
| 分题型图 | `outputs/viz_by_type/` |
| QA 案例图 | `outputs/viz_qa_cases/` |
| 审计 JSON | `outputs/viz_by_type/uid_reid_inventory_audit.json` |

```bash
# 分题型 slot/inventory 可视化
python scripts/visualize_anet_types_inventory.py \
  --stage3_checkpoint outputs/stage3_vqa_withoutlora/checkpoints/epoch02.ckpt \
  --output_dir outputs/viz_by_type

# uid / re-ID / inventory 定量审计
python scripts/analyze_uid_reid_inventory.py \
  --stage3_checkpoint outputs/stage3_vqa_withoutlora/checkpoints/epoch02.ckpt \
  --selection_file outputs/viz_by_type/selection.json
```

---

## 10. 一句话总结

**Stage3 训练配方没有明显训错，但它在用冻结的、碎 uid 膨胀的 object token，去学习 VI-100K 的长叙述分布；ActivityNet 要的短答、计数和 yes-no 与管道输出和训练目标都不匹配。要涨分，必须先修 uid/inventory 管道（或数据），而不是继续只训 projector。**
