"""
Temporal Narrative Module for SlotNarrative.

Object State Space Model components:
- ObservationExtractor: attention-grounded sufficient statistics (0 params)
- TrajectoryEncoder: 1D causal conv state transition
- TrajPredHead: future observation prediction (proxy task)
- PresenceEstimator: observation reliability estimation
- MemoryBank: persistent state under occlusion (Phase A + B)
"""

from .presence_estimator import PresenceEstimator, AttentionStatistics, build_presence_estimator
from .trajectory_encoder import TrajectoryEncoder, TrajPredHead, OpticalFlowPooling, XTYTProfileStats, CausalConv1D
from .observation_extractor import ObjectObservationExtractor
from .memory_bank import PresenceGatedStateHold, ObjectMemoryBank

__all__ = [
    # Observation
    'AttentionStatistics',
    'OpticalFlowPooling',
    'XTYTProfileStats',
    'ObjectObservationExtractor',
    # State transition
    'TrajectoryEncoder',
    'TrajPredHead',
    'CausalConv1D',
    # Presence & memory
    'PresenceEstimator',
    'build_presence_estimator',
    'PresenceGatedStateHold',
    'ObjectMemoryBank',
]
