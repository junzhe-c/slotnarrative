"""
Unified Object Observation Extractor for SlotNarrative Stage 2.

Extracts per-object observation as a sufficient statistic decomposition
of attention-grounded visual evidence. Three orthogonal aspects:

  1. Spatial layout (12d): position, size, shape from attention distribution
  2. Motion dynamics (6d): displacement, speed, appearance change from flow
  3. Morphological shape (8d): higher-order attention profile moments

All sub-extractors are zero-parameter and fully differentiable.
The unified wrapper provides consistent interface and optional
feature normalization.
"""

import torch
import torch.nn as nn
from typing import Optional

from .presence_estimator import AttentionStatistics
from .trajectory_encoder import OpticalFlowPooling, XTYTProfileStats


class ObjectObservationExtractor(nn.Module):
    """
    Unified observation extractor: attention + features → per-object observation.
    
    Wraps AttentionStatistics (12d), OpticalFlowPooling (6d), and
    XTYTProfileStats (8d) into a single module with consistent interface.
    
    The three sources are not independent modules glued together, but
    three orthogonal cuts of the same attention-conditioned observation:
      - Spatial: WHERE is the object, how big, what shape (1st-2nd moments)
      - Motion: HOW is it moving (displacement field pooled by attention)
      - Morphology: WHAT is its contour shape (3rd-4th moments of profile)

    All inputs are detached — no gradient flows back to SA or SigLIP.
    
    Args:
        spatial_size: H = W of patch grid (27 for SigLIP 384/14)
        enable_motion: whether to include motion statistics (Step 2+)
        enable_morphology: whether to include XT/YT profile stats (Step 3+)
        clamp_kurtosis: clamp range for excess kurtosis (noise control)
    """
    
    def __init__(
        self,
        spatial_size: int = 27,
        enable_motion: bool = True,
        enable_morphology: bool = True,
        clamp_kurtosis: float = 6.0,
    ):
        super().__init__()
        self.enable_motion = enable_motion
        self.enable_morphology = enable_morphology
        self.clamp_kurtosis = clamp_kurtosis
        
        # Source A: Spatial statistics (12d)
        self.spatial = AttentionStatistics(spatial_size=spatial_size)
        
        # Source B: Motion statistics (6d)
        if enable_motion:
            self.motion = OpticalFlowPooling(spatial_size=spatial_size)
        
        # Source C: Morphology statistics (8d)
        if enable_morphology:
            self.morphology = XTYTProfileStats(spatial_size=spatial_size)
        
        # Compute output dim dynamically from sub-modules
        self._output_dim = 12  # spatial always 12d
        if enable_motion:
            self._output_dim += self.motion.output_dim  # 5d (current) or 6d (if confidence added)
        if enable_morphology:
            self._output_dim += self.morphology.output_dim  # 8d
    
    @property
    def output_dim(self) -> int:
        return self._output_dim
    
    def forward(
        self,
        attention: torch.Tensor,
        vision_features: Optional[torch.Tensor] = None,
        attention_slot_normalized: Optional[torch.Tensor] = None,
        scene_cut_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extract per-object observation.

        Args:
            attention: (B, T, K, N) PATCH-normalized slot attention maps
                (MUST be detached). Each slot's attention sums to 1 over patches.
            vision_features: (B, T, N, D_v) raw SigLIP features (MUST be detached)
                             Required only when enable_motion=True
            attention_slot_normalized: (B, T, K, N) SLOT-normalized attention
                (sum_k = 1). Optional. Used ONLY for meaningful "mass" feature
                in AttentionStatistics. Strongly recommended for real video
                pipelines — otherwise observation[..., 2] (mass) collapses to
                a near-constant 1/N.
            scene_cut_mask: (B, T-1) bool, forwarded to motion extraction so
                cross-shot frame differences are not treated as optical flow.

        Returns:
            observation: (B, T, K, D_o) where D_o depends on enabled sources
        """
        parts = []
        
        # Source A: Spatial statistics (12d)
        spatial_stats = self.spatial(
            attention,
            attention_slot_normalized=attention_slot_normalized,
        )  # (B, T, K, 12)
        parts.append(spatial_stats)
        
        # Source B: Motion statistics (6d)
        if self.enable_motion:
            assert vision_features is not None, \
                "vision_features required when enable_motion=True"
            motion_stats = self.motion(
                vision_features,
                attention,
                scene_cut_mask=scene_cut_mask,
            )  # (B, T, K, 5)
            parts.append(motion_stats)
        
        # Source C: Morphology statistics (8d)
        if self.enable_morphology:
            morph_stats = self.morphology(attention)  # (B, T, K, 8)
            # Clamp high-order moments to reduce noise sensitivity
            if self.clamp_kurtosis > 0:
                # dims 1, 3 are x_kurt, y_kurt (excess kurtosis)
                morph_stats = morph_stats.clone()
                morph_stats[..., 1] = morph_stats[..., 1].clamp(-2, self.clamp_kurtosis)
                morph_stats[..., 3] = morph_stats[..., 3].clamp(-2, self.clamp_kurtosis)
                # dims 0, 2 are skewness — also clamp
                morph_stats[..., 0] = morph_stats[..., 0].clamp(-3, 3)
                morph_stats[..., 2] = morph_stats[..., 2].clamp(-3, 3)
            parts.append(morph_stats)
        
        observation = torch.cat(parts, dim=-1)  # (B, T, K, D_o)
        return observation
    
    def get_spatial_stats(self, observation: torch.Tensor) -> torch.Tensor:
        """Extract spatial stats (first 12 dims) from observation."""
        return observation[..., :12]
    
    def get_centroids(self, observation: torch.Tensor) -> torch.Tensor:
        """Extract centroids (cx, cy) from observation. Returns (B, T, K, 2)."""
        return observation[..., :2]
    
    def get_mass(self, observation: torch.Tensor) -> torch.Tensor:
        """Extract mass (dim 2) from observation. Returns (B, T, K)."""
        return observation[..., 2]
    
    def get_entropy(self, observation: torch.Tensor) -> torch.Tensor:
        """Extract entropy (dim 7) from observation. Returns (B, T, K)."""
        return observation[..., 7]
    
    def get_peak(self, observation: torch.Tensor) -> torch.Tensor:
        """Extract max_attn/peak (dim 6) from observation. Returns (B, T, K)."""
        return observation[..., 6]
