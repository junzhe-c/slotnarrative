"""
Combined Loss for Slot Video Encoder.

将所有loss按权重组合，提供统一的训练接口。

Loss组成：
    Total = w_c * L_contrast + w_r * L_reconstruction + w_s * L_smoothness 
          + w_p * L_predictive + w_d * L_diversity

推荐权重（可根据实验调整）：
    - contrast: 1.0 (核心loss)
    - reconstruction: 1.0 (防止信息丢失)
    - smoothness: 0.1 (辅助，权重不宜过大)
    - predictive: 0.5 (学习动态)
    - diversity: (removed; set weight=0)
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any

from .slot_contrast import SlotContrastLoss
from .reconstruction_loss import ReconstructionLoss
from .smoothness_loss import TemporalSmoothnessLoss
from .predictive_loss import PredictiveLoss


class CombinedSlotLoss(nn.Module):
    """
    Combined loss for Slot Video Encoder training.
    
    Supports flexible combination of multiple loss functions with configurable weights.
    Any loss with weight=0 will be disabled (not computed).
    
    Args:
        slot_dim: Slot dimension (required for predictive loss)
        contrast_weight: Weight for SlotContrast loss
        reconstruction_weight: Weight for reconstruction loss
        smoothness_weight: Weight for temporal smoothness loss
        predictive_weight: Weight for predictive loss
        diversity_weight: Weight for diversity loss
        contrast_cfg: Additional config for contrast loss
        reconstruction_cfg: Additional config for reconstruction loss
        predictive_cfg: Additional config for predictive loss
        diversity_cfg: Additional config for diversity loss
    """
    
    def __init__(
        self,
        slot_dim: int = 256,
        # Loss weights
        contrast_weight: float = 1.0,
        reconstruction_weight: float = 1.0,
        smoothness_weight: float = 0.1,
        predictive_weight: float = 0.5,
        diversity_weight: float = 0.1,
        # Loss-specific configs
        contrast_cfg: Optional[Dict[str, Any]] = None,
        reconstruction_cfg: Optional[Dict[str, Any]] = None,
        predictive_cfg: Optional[Dict[str, Any]] = None,
        diversity_cfg: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        
        self.slot_dim = slot_dim
        
        # Store weights
        self.weights = nn.ParameterDict()  # Not actual parameters, just for organization
        self._weights = {
            'contrast': contrast_weight,
            'reconstruction': reconstruction_weight,
            'smoothness': smoothness_weight,
            'predictive': predictive_weight,
            'diversity': diversity_weight,
        }
        
        # Default configs
        contrast_cfg = contrast_cfg or {}
        reconstruction_cfg = reconstruction_cfg or {}
        predictive_cfg = predictive_cfg or {}
        diversity_cfg = diversity_cfg or {}
        
        # Initialize losses (only if weight > 0)
        self.contrast_loss = None
        if contrast_weight > 0:
            self.contrast_loss = SlotContrastLoss(
                temperature=contrast_cfg.get('temperature', 0.1),
                normalize=contrast_cfg.get('normalize', True),
                bidirectional=contrast_cfg.get('bidirectional', True),
            )
        
        self.reconstruction_loss = None
        if reconstruction_weight > 0:
            self.reconstruction_loss = ReconstructionLoss(
                loss_type=reconstruction_cfg.get('type', 'mse'),
                normalize=reconstruction_cfg.get('normalize', False),
            )
        
        self.smoothness_loss = None
        if smoothness_weight > 0:
            self.smoothness_loss = TemporalSmoothnessLoss(
                loss_type='mse',
                normalize=True,
            )
        
        self.predictive_loss = None
        if predictive_weight > 0:
            self.predictive_loss = PredictiveLoss(
                slot_dim=slot_dim,
                hidden_dim=predictive_cfg.get('hidden_dim', slot_dim * 2),
                num_layers=predictive_cfg.get('num_layers', 2),
                loss_type=predictive_cfg.get('type', 'mse'),
                detach_target=predictive_cfg.get('detach_target', True),
            )
        
        self.diversity_loss = None
        if diversity_weight > 0:
            raise NotImplementedError(
                "diversity_loss module was removed; set diversity.weight=0 in config"
            )
    
    def forward(
        self,
        slots: torch.Tensor,
        features: Optional[torch.Tensor] = None,
        reconstruction: Optional[torch.Tensor] = None,
        reconstruction_target: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            slots: (B, T, K, D) slot representations
            features: (B, T, N, D) adapted features (for smoothness, etc.)
            reconstruction: (B, T, N, D_v) decoded features from decoder
            reconstruction_target: (B, T, N, D_v) target for reconstruction (vision_features)
            mask: (B, T) validity mask
            
        Returns:
            Dict containing:
                - 'loss': total weighted loss
                - Individual loss values (e.g., 'contrast_loss', 'reconstruction_loss')
                - Metrics (e.g., 'contrast_acc', 'velocity', 'avg_slot_distance')
        """
        device = slots.device
        total_loss = torch.tensor(0.0, device=device)
        results = {}
        
        # ==================== Contrast Loss ====================
        if self.contrast_loss is not None:
            contrast_out = self.contrast_loss(slots, mask)
            weighted_loss = self._weights['contrast'] * contrast_out['loss']
            total_loss = total_loss + weighted_loss
            
            results['contrast_loss'] = contrast_out['loss']
            results['contrast_loss_weighted'] = weighted_loss
            results['contrast_acc'] = contrast_out.get('accuracy', torch.tensor(0.0))
            if 'loss_forward' in contrast_out:
                results['contrast_loss_forward'] = contrast_out['loss_forward']
            if 'loss_backward' in contrast_out:
                results['contrast_loss_backward'] = contrast_out['loss_backward']
        
        # ==================== Reconstruction Loss ====================
        # 重要：使用 reconstruction_target (vision_features)，不是 features (adapted_features)
        if self.reconstruction_loss is not None:
            target = reconstruction_target if reconstruction_target is not None else features
            if target is not None and reconstruction is not None:
                recon_out = self.reconstruction_loss(reconstruction, target, mask)
                weighted_loss = self._weights['reconstruction'] * recon_out['loss']
                total_loss = total_loss + weighted_loss
                
                results['reconstruction_loss'] = recon_out['loss']
                results['reconstruction_loss_weighted'] = weighted_loss
            else:
                # Log warning but don't fail
                results['reconstruction_loss'] = torch.tensor(0.0, device=device)
        
        # ==================== Smoothness Loss ====================
        if self.smoothness_loss is not None:
            smooth_out = self.smoothness_loss(slots, mask)
            weighted_loss = self._weights['smoothness'] * smooth_out['loss']
            total_loss = total_loss + weighted_loss
            
            results['smoothness_loss'] = smooth_out['loss']
            results['smoothness_loss_weighted'] = weighted_loss
            results['velocity'] = smooth_out.get('velocity', torch.tensor(0.0))
        
        # ==================== Predictive Loss ====================
        if self.predictive_loss is not None:
            pred_out = self.predictive_loss(slots, mask)
            weighted_loss = self._weights['predictive'] * pred_out['loss']
            total_loss = total_loss + weighted_loss
            
            results['predictive_loss'] = pred_out['loss']
            results['predictive_loss_weighted'] = weighted_loss
            results['prediction_error'] = pred_out.get('prediction_error', torch.tensor(0.0))
        
        # ==================== Diversity Loss ====================
        if self.diversity_loss is not None:
            div_out = self.diversity_loss(slots, mask)
            weighted_loss = self._weights['diversity'] * div_out['loss']
            total_loss = total_loss + weighted_loss
            
            results['diversity_loss'] = div_out['loss']
            results['diversity_loss_weighted'] = weighted_loss
            results['avg_slot_distance'] = div_out.get('avg_slot_distance', torch.tensor(0.0))
            results['min_slot_distance'] = div_out.get('min_slot_distance', torch.tensor(0.0))
        
        results['loss'] = total_loss
        return results
    
    def get_weights(self) -> Dict[str, float]:
        """Return current loss weights."""
        return self._weights.copy()
    
    def set_weight(self, loss_name: str, weight: float):
        """
        Dynamically update a loss weight.
        
        Useful for curriculum learning or loss scheduling.
        """
        if loss_name not in self._weights:
            raise ValueError(f"Unknown loss: {loss_name}")
        self._weights[loss_name] = weight


def build_combined_loss(config: Dict[str, Any]) -> CombinedSlotLoss:
    """
    Build CombinedSlotLoss from config.
    
    Args:
        config: Configuration dictionary with structure:
            {
                'slot_dim': 256,
                'contrast': {'weight': 1.0, 'temperature': 0.1, ...},
                'reconstruction': {'weight': 1.0, 'type': 'mse', ...},
                'smoothness': {'weight': 0.1},
                'predictive': {'weight': 0.5, 'hidden_dim': 512, ...},
                'diversity': {'weight': 0.1, 'type': 'hinge', 'margin': 0.5},
            }
    
    Returns:
        CombinedSlotLoss instance
    """
    slot_dim = config.get('slot_dim', 256)
    
    # Extract weights and configs
    contrast_cfg = config.get('contrast', {})
    reconstruction_cfg = config.get('reconstruction', {})
    smoothness_cfg = config.get('smoothness', {})
    predictive_cfg = config.get('predictive', {})
    diversity_cfg = config.get('diversity', {})
    
    return CombinedSlotLoss(
        slot_dim=slot_dim,
        contrast_weight=contrast_cfg.get('weight', 1.0),
        reconstruction_weight=reconstruction_cfg.get('weight', 1.0),
        smoothness_weight=smoothness_cfg.get('weight', 0.1),
        predictive_weight=predictive_cfg.get('weight', 0.5),
        diversity_weight=diversity_cfg.get('weight', 0.1),
        contrast_cfg=contrast_cfg,
        reconstruction_cfg=reconstruction_cfg,
        predictive_cfg=predictive_cfg,
        diversity_cfg=diversity_cfg,
    )
