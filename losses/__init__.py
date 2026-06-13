"""
Loss functions for Slot Video Encoder.

模块说明：
- slot_contrast: 时序一致性对比学习loss（核心，已与官方对齐）
- reconstruction_loss: 特征重构loss
- smoothness_loss: 时序平滑loss
- predictive_loss: 预测loss
- combined_loss: 组合所有loss
- presence_loss: SlotNarrative presence 监督
"""

# Contrast Loss (核心，官方实现)
from .slot_contrast import (
    SlotContrastLoss,
    SlotContrastLossWithHardNegatives,
    IntraVideoSlotContrastLoss,
    BatchVideoSlotContrastLoss,
    slot_contrast_loss,
    intra_video_slot_contrast_loss,
    batch_video_slot_contrast_loss,
)

# Reconstruction Loss
from .reconstruction_loss import (
    ReconstructionLoss,
    reconstruction_loss,
)

# SRL-inspired mutual refinement loss
from .srl_loss import SynergisticRepresentationLoss

# Temporal Smoothness Loss
from .smoothness_loss import (
    TemporalSmoothnessLoss,
    temporal_smoothness_loss,
)

# Predictive Loss
from .predictive_loss import (
    SlotPredictor,
    PredictiveLoss,
    predictive_loss,
)

# Combined Loss
from .combined_loss import (
    CombinedSlotLoss,
    build_combined_loss,
)

# SlotNarrative: Presence Estimation Loss (Stage 1 Tier 1)
from .presence_loss import (
    PresenceLoss,
    compute_gt_presence_labels,
    match_slots_to_gt,
)


__all__ = [
    # Contrast (官方实现)
    'SlotContrastLoss',
    'SlotContrastLossWithHardNegatives',
    'IntraVideoSlotContrastLoss',
    'BatchVideoSlotContrastLoss',
    'slot_contrast_loss',
    'intra_video_slot_contrast_loss',
    'batch_video_slot_contrast_loss',
    # Reconstruction
    'ReconstructionLoss',
    'reconstruction_loss',
    # SRL
    'SynergisticRepresentationLoss',
    # Smoothness
    'TemporalSmoothnessLoss',
    'temporal_smoothness_loss',
    # Predictive
    'SlotPredictor',
    'PredictiveLoss',
    'predictive_loss',
    # Combined
    'CombinedSlotLoss',
    'build_combined_loss',
    # SlotNarrative: Presence Loss
    'PresenceLoss',
    'compute_gt_presence_labels',
    'match_slots_to_gt',
]
