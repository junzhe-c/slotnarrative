# SlotNarrative 全流程代码与模型审计

日期：2026-06-13

范围：Stage1 训练、Stage2 训练、Stage3 QA 训练、ActivityNet-QA 推理与 GPT 评分。

## 1. 总结

当前工程不是单纯的 eval bug，也不是单纯的 LLM 能力问题。

最核心的问题是：

1. Stage1 尚未稳定学到物体级瓶颈，历史诊断的碎片化比例约 56.4%。
2. Stage2 的监督、presence、memory 都建立在同一份 slot attention 上，主要是在重新解释 Stage1 输出，没有引入独立视觉信息。
3. Stage3 在问题出现之前就把整段视频压成固定 inventory。对于颜色、计数、空间、天气等问题，被压掉的信息无法由 LLM 恢复。
4. Stage3 训练数据是长描述且 Yes/No 极不平衡，与 ActivityNet-QA 的短答案分布不匹配。

因此，不建议继续在当前链路末端增加新的后处理约束。优先级应是：

1. 修正实现问题并重跑。
2. 用简单基线判断 Stage2 是否真的提供增益。
3. 若保留 object-centric 主线，重做 Stage1 的物体瓶颈或改成问题条件化读取。
4. 删除不能带来独立信息的补丁型模块。

## 2. 当前训练与推理流程

### Stage1

```text
100 个均匀采样位置
  -> 随机 8 帧连续 chunk
  -> frozen SigLIP, 729 x 1152 patch features/frame
  -> feature adapter, 1152 -> 256
  -> recurrent Slot Attention, K=11
  -> slot predictor
  -> DINOSAUR decoder 重建 SigLIP features
  -> L_rec + scheduled L_reg/L_CL + SlotContrast + optional content anchor
```

训练目标希望同时得到可重建、跨帧稳定、内容可辨的 slot。

### Stage2

```text
frozen Stage1 over 100 frames
  -> attention spatial statistics, 12d
  -> approximate optical flow, 5d
  -> morphology statistics, 8d
  -> observation, 25d
  -> causal Conv1D trajectory, 64d
  -> future observation prediction
  -> pseudo-label presence
  -> parameter-free Memory Bank and re-ID
```

真正可训练的核心是 TrajectoryEncoder、TrajPredHead、PresenceEstimator。
Memory Bank 没有可训练参数。

### Stage3

```text
frozen Stage1 + Stage2
  -> clip-level instance IDs
  -> at most 16 objects
  -> 16 identity tokens
  -> 8 x 16 segment state tokens
  -> total 144 visual tokens
  -> Qwen2-7B, projector + optional LoRA
```

当前 identity 和 state 可使用 attention-pooled SigLIP appearance，但 object
inventory 仍由 Stage1/2 的 slot 和 re-ID 决定。

### ActivityNet-QA

```text
load 100 frames
  -> scene-cut detection
  -> Stage3 generate
  -> multi-GPU JSONL shards
  -> strict merge
  -> GPT judge
  -> overall and per-type metrics
```

## 3. 代码审计结果

### 已修复，影响结果可信度

1. Stage1 验证集原来每次随机选择 8 帧 chunk，导致 val loss 和 best
   checkpoint 不可重复。现在验证固定使用中心 chunk。
2. Stage1 的 best checkpoint 原来监控跨阶段定义会变化的 `val/loss`。
   L_CL/L_SC 开启前后的总 loss 不可比较。现在监控 `val/loss_rec`。
3. 连续多次视频解码失败原来返回全黑视频继续训练。现在直接报错，避免静默污染。
4. Stage2 启动脚本默认配置路径错误，CLI 参数与 Python parser 不一致。
5. Stage2 在冻结 Stage1 时允许不加载 Stage1 checkpoint，可能训练一个随机冻结
   backbone。现在强制要求 Stage1 checkpoint 或 Stage2 resume checkpoint。
6. Stage2/Stage3 的 `p_exist` 传递不一致。Stage3 memory 原来把
   `p_visible` 当成 `p_exist`，现在使用 PresenceEstimator 的真实输出。
7. Memory 普通帧权重在 Stage2 配置中总和为 1.3，但代码没有归一化；
   scene-cut 分支却归一化。相同 `reid_threshold` 实际使用了不同标尺。
   现在两个分支都归一化。
8. Stage3 原来没有传入 `w_identity_cut` 和 `w_patch_cut`，配置值被忽略。
9. scene cut 原来只重置 Slot Attention 和 Memory 速度，没有重置光流、
   temporal diff 和 causal convolution history。现在每个 shot 独立编码轨迹。
10. Stage3 启动脚本现在显式传入 Stage2 yaml。未来 checkpoint 会记录实际
    Stage2 runtime config，eval 配置不匹配时直接失败。
11. Stage2/Stage3 checkpoint 关键模块缺失时原来只 warning，可能继续使用随机
    模块评测。现在严格失败。
12. ActivityNet loader 原来丢失 `answer_type`，per-type 分析不可信。
13. 一个坏样本原来会丢掉整个 eval batch。现在递归拆 batch，只隔离坏样本。
14. shard merge 原来不检查重复和缺失 question ID。现在严格检查完整性。
15. 复用旧 eval 目录可能把不同 checkpoint 的分片混在一起。现在默认拒绝。
16. GPT judge parser 原来接受非法 pred 和越界 score。现在只接受 yes/no 和 0..5。
17. GPT judge 的 type=0 原来会被 `or` 当成空值，并且整数 type 的日志格式会报错。
18. judge resume 原来会把失败重试的重复行重复计入汇总。现在按 question ID
    使用最新结果，并检查输入输出集合一致。
19. 短视频原来用黑帧补到 100 帧，制造人工 scene cut。现在重复最后一帧。

### 需要重训后才能验证

以下修复改变了模型实际输入分布，旧 checkpoint 的 QA 分数不能代表修复后模型：

1. Stage2 轨迹按 shot 重启。
2. Memory 普通帧 re-ID score 归一化。
3. Stage2 与 Stage3 使用完全一致的 runtime config。
4. `p_exist` 在 Stage3 memory 中正确生效。

建议至少重新训练 Stage2，再重新训练 Stage3。旧的 43.61% 可以保留为历史
baseline，但不能与新代码下只重跑 eval 的结果作公平比较。

## 4. 历史 QA 结果说明了什么

已知现象：

1. ActivityNet-QA overall 约 43.61%。
2. epoch1 到 epoch2，训练 loss 明显下降，但准确率只增加约 0.65 point。
3. LoRA 与 frozen LLM 结果接近。
4. 直接 patch bypass 下降到约 42.23%。
5. Temporal 和 Spatial 约 20%，Color/Object/Number 约 30%。
6. Yes/No 有明显 yes bias，训练数据 Yes:No 约 28:1。
7. Stage1 历史碎片化约 56.4%。
8. Stage2 相邻轨迹 cosine 约 0.97 到 0.99。
9. identity 修复显著降低 U/K，但仍观察到同帧远距离误合并。

这些结果共同排除了“只要继续调 LoRA、学习率或 prompt 就能解决”的解释。

### Stage1 是首要表示瓶颈

Stage1 的 reconstruction objective 并不要求一个 slot 对应一个真实物体。
decoder 有固定位置 query，Slot Attention 也有固定 slot 初始化。模型可以通过
空间块、纹理块和 slot channel code 完成重建与 temporal contrast。

`contrast_acc` 接近 1.0 并不能证明 identity 学好，反而可能说明同 slot index
跨帧匹配是一个过于容易的捷径。

ContentAnchor 能让 slot 读出所关注区域的 appearance，但它仍没有提供
instance-level grouping 监督。它可能改善“slot 里有什么”，但不保证
“一个 slot 是一个完整物体”。

### Stage2 主要在放大或整理 Stage1

Stage2 的 25d observation、presence pseudo-label、memory signals 都来自同一组
attention、slot 和 SigLIP feature。它们没有独立标签来判断 attention 是否真的
覆盖一个物体。

因此 Stage2 可以改善 bookkeeping，但不能从碎片 slot 中恢复已经丢失的物体边界。
旧代码中的跨 shot 泄漏和 re-ID 标尺问题还会进一步制造轨迹平滑与误合并。

### Stage3 在问题出现前做了过强压缩

Video QA 的理想形式是：

```text
answer = f(video evidence selected by question, question)
```

当前形式更接近：

```text
inventory = compress(video)        # 与问题无关
answer = f(inventory, question)
```

如果问题是颜色、人数、天气、左右关系或某个短暂动作，问题相关证据可能在构建
inventory 时已经被删除。LLM 不能恢复没有进入 token 的信息。

patch bypass 的负收益不证明 patch 信息无用。该实验只是把一组新初始化、未经过
问题选择的 patch token 直接附加给 LLM。它测试的是这种注入方式，不是 patch
evidence 本身的价值。

## 5. 模型的核心应该是什么

SlotNarrative 的合理核心不是 Memory Bank、25d observation 或多个 loss。

核心命题应当是：

> 用一个小而稳定的时空实体瓶颈，把视频中的主体、状态变化和关系保留下来，
> 再让语言模型根据问题读取这些证据。

这个命题只需要三个能力：

1. Visual evidence：保留可回答问题的外观和空间证据。
2. Temporal binding：同一实体跨时间可关联，状态变化可读取。
3. Question-conditioned selection：不同问题读取不同证据。

当前模型在第二项上堆了最多机制，但第一项不稳定，第三项基本缺失。

## 6. 是否需要继续增加模块或约束

默认答案是不需要。

只有满足以下至少一项时，新增模块才合理：

1. 引入当前系统没有的独立信息，例如 segmentation/tracking pseudo-label。
2. 实现问题条件化读取，防止问题相关证据在固定压缩时丢失。
3. 替换两个以上现有模块，使总复杂度下降。

不建议继续增加：

1. 基于同一 attention statistics 的新 pseudo-label。
2. 新的 re-ID 权重、阈值或空间排斥 loss 作为主改进。
3. 更多同时启用的 Stage1 auxiliary loss。
4. 在固定 144 token inventory 后继续增加后处理分类头。

## 7. 建议的减法架构

### 路线 A：验证 object-centric 是否真的有用

```text
SigLIP
  -> recurrent temporal slots
  -> all slot-time tokens
  -> question-conditioned resampler/cross-attention
  -> Qwen
```

删除或旁路：

1. 手工 25d observation。
2. TrajPredHead。
3. pseudo presence。
4. parameter-free Memory Bank。
5. 固定 identity/state typed inventory。

temporal slots 本身负责短程绑定。问题条件化 resampler 负责从完整 slot-time
证据中选出少量 token。若需要长程 identity，可在这一层使用一个可学习的软匹配，
而不是单独的启发式 memory 系统。

### 路线 B：建立非 object-centric 强基线

```text
SigLIP spatiotemporal patch/grid tokens
  -> 1 到 2 层 question-conditioned resampler
  -> Qwen
```

这不是最终一定采用的模型，而是用于回答最重要的问题：

> 当前 object-centric pipeline 是否比一个简单、信息保留更充分的视觉接口更好？

如果简单基线超过完整 Stage1+2+3，就应先停止修补 Stage2。

## 8. 最小实验矩阵

1. B0：question-only，视觉 token 全置零。
2. B1：SigLIP temporal global/grid token + projector。
3. B2：Stage1 slot-time token + projector，不使用 Stage2。
4. B3：Stage1 slot-time token + question-conditioned resampler。
5. B4：当前完整 Stage1+2+3。

统一使用同一份短答案、平衡 Yes/No 的训练集和同一 ActivityNet validation split。

关键判定：

1. B2 >= B4：删除 Stage2。
2. B1 >= B2：Stage1 的 object bottleneck 尚未提供价值，先修 Stage1。
3. B3 > B2：问题条件化读取是必要能力，值得保留。
4. shuffle/reverse/swap video 几乎不降分：模型仍主要依赖语言先验。
5. frozen LLM 与 LoRA 接近：先修视觉证据和数据目标，不继续调 LoRA。

## 9. 推荐执行顺序

1. 用修复后的代码重新训练 Stage2 和 Stage3，得到干净 baseline。
2. 同时实现 B1、B2 两个简单基线，不增加新复杂系统。
3. 根据 B1/B2/B4 决定是否保留 Stage2。
4. 若 object-centric 有增益，再做 B3 的 question-conditioned resampler。
5. 最后才考虑是否需要独立 segmentation/tracking supervision。

当前最重要的研究问题不是“还缺哪个模块”，而是：

> 现有每一级压缩是否保留了回答问题所需的信息，以及该级是否比删除它更好。
