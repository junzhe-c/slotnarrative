"""
Slot attention modules.
"""

from .slot_attention import SlotAttention, SlotAttentionEncoder
from .sinkhorn_alignment import SinkhornAligner, sinkhorn_match_batch, apply_permutation
from .hungarian_alignment import HungarianAligner, hungarian_match_batch
from .xtyt_motion import XTYTMotionFeatures, XTYTMotionEncoder
from .deformation import DeformationModule, MLPResidualDeformation, FiLMDeformation
from .empty_slot_gate import EmptySlotGate, compute_slot_mask
from .feature_adapter import FeatureAdapter, PositionalEncoding

__all__ = [
    'SlotAttention',
    'SlotAttentionEncoder',
    # Alignment (Sinkhorn is the default)
    'SinkhornAligner',
    'sinkhorn_match_batch',
    'apply_permutation',
    # Legacy alignment (deprecated, kept for ablation)
    'HungarianAligner',
    'hungarian_match_batch',
    # Motion
    'XTYTMotionFeatures',
    'XTYTMotionEncoder',
    # Deformation
    'DeformationModule',
    'MLPResidualDeformation',
    'FiLMDeformation',
    # Gates
    'EmptySlotGate',
    'compute_slot_mask',
    # Feature processing
    'FeatureAdapter',
    'PositionalEncoding',
]
