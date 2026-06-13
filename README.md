# Slot Video Encoder (Stage 1)

基于Slot Attention的视频编码器，用于学习时序一致的对象表示。

## 项目目标

训练一个slot-based video encoder，实现：
- 将视频分解为时序一致的对象槽位(slots)
- 为后续与Video-LLM集成(Stage 2)提供结构化表示

## 项目结构

```
slot_video_encoder/
├── configs/
│   └── default.yaml              # 默认配置
├── data/
│   ├── base_dataset.py           # 数据集基类
│   ├── movi_dataset.py           # MOVi数据集加载
│   ├── transforms.py             # 视频预处理
│   └── build.py                  # 数据集构建工厂
├── models/
│   ├── vision_encoder/           # 视觉编码器(SigLIP)
│   ├── slot_modules/             # Slot Attention模块
│   ├── temporal/                 # 时序交互层
│   └── decoder/                  # 特征解码器
├── losses/
│   ├── slot_contrast.py          # SlotContrast损失
│   ├── feature_recon.py          # 重构损失
│   ├── temporal_smooth.py        # 平滑损失
│   └── predictive.py             # 预测损失
├── engine/
│   ├── trainer.py                # 训练器
│   └── evaluator.py              # 评估器
├── utils/
│   └── config.py                 # 配置工具
├── scripts/
│   └── train.py                  # 训练入口
└── tests/
    └── test_data_loading.py      # 数据加载测试
```

## 安装

### 1. 创建环境

```bash
conda create -n slot_vlm python=3.10 -y
conda activate slot_vlm
```

### 2. 安装PyTorch

```bash
# CUDA 11.8
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
```

### 3. 安装其他依赖

```bash
pip install -r requirements.txt
```

### 4. 验证安装

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

## 数据准备

### MOVi-E数据集（推荐）

数据会自动通过HuggingFace下载：

```python
from data import MOViDataset

dataset = MOViDataset(
    level='e',
    split='train',
    num_frames=16,
    image_size=(224, 224)
)
```

### 测试数据加载

```bash
python tests/test_data_loading.py
```

## 训练

### 基本训练

```bash
python scripts/train.py --config configs/default.yaml
```

### 调试模式（少量数据）

```bash
python scripts/train.py --config configs/default.yaml --debug
```

## Loss设计

| Loss | 目标 | 权重 |
|------|------|------|
| SlotContrast | 时序一致性 | 1.0 |
| Reconstruction | 防止退化 | 1.0 |
| Smoothness | 平滑变化 | 0.1 |
| Predictive | 动态预测 | 0.5 |

## 下一步（Stage 2）

训练完成后，slot encoder会输出 `(B, T, K, D)` 形状的slot tokens，可以：
1. 与LLaVA-OneVision的visual tokens拼接
2. 通过投影层映射到LLM空间
3. 进行视频问答等下游任务微调

## 参考论文

- [Temporally Consistent Object-Centric Learning by Contrasting Slots](https://arxiv.org/abs/2311.02462) (CVPR 2025)
- [Rethinking Image-to-Video Adaptation: An Object-Centric Perspective](https://arxiv.org/abs/2407.06782) (ECCV 2024)
- [VideoOrion: Tokenizing Object Dynamics in Videos](https://arxiv.org/abs/2411.16156)
