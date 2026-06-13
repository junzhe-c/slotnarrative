"""
Temporal Smoothness Loss for Slot Video Encoder.

鼓励slot表示在时间上平滑变化，避免剧烈跳变。

原理：
    惩罚相邻帧slot表示的差异
    Loss = Σ_t ||s^t - s^{t+1}||²

为什么需要：
    - 物体运动通常是连续的，slot表示也应该平滑
    - 防止模型学到"每帧独立"的表示
    - 权重要小（0.1左右），否则会让所有帧的slot相同
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class TemporalSmoothnessLoss(nn.Module):
    """
    Temporal smoothness loss.
    
    Penalizes rapid changes in slot representations across time.
    
    Args:
        loss_type: 'mse' or 'l1'
        normalize: Whether to L2-normalize slots before computing
    """
    
    def __init__(
        self,
        loss_type: str = 'mse',
        normalize: bool = True,
    ):
        super().__init__()
        self.loss_type = loss_type.lower()
        self.normalize = normalize
        
        if self.loss_type not in ['mse', 'l1']:
            raise ValueError(f"Unknown loss type: {loss_type}. Choose from 'mse', 'l1'")
    
    def forward(
        self,
        slots: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute temporal smoothness loss.
        
        Args:
            slots: (B, T, K, D) slot representations
            mask: (B, T) optional validity mask
            
        Returns:
            Dict containing:
                - 'loss': scalar loss value
                - 'velocity': average temporal change magnitude (for monitoring)
        """
        B, T, K, D = slots.shape
        device = slots.device
        
        # Need at least 2 frames for temporal loss
        if T < 2:
            return {
                'loss': torch.tensor(0.0, device=device),
                'velocity': torch.tensor(0.0, device=device),
            }
        
        # Optionally normalize
        if self.normalize:
            slots = F.normalize(slots, dim=-1)
        
        # Compute temporal difference: (B, T-1, K, D)
        diff = slots[:, 1:] - slots[:, :-1]
        
        # Compute loss per frame pair
        if self.loss_type == 'mse':
            loss_per_pair = (diff ** 2).mean(dim=(-2, -1))  # (B, T-1)
        elif self.loss_type == 'l1':
            loss_per_pair = diff.abs().mean(dim=(-2, -1))  # (B, T-1)
        
        # Compute average velocity (L2 norm of change) for monitoring
        velocity = diff.norm(dim=-1).mean()  # Average across all slots and pairs
        
        # Apply mask if provided
        if mask is not None:
            # For pair (t, t+1), both frames should be valid
            pair_mask = mask[:, :-1] * mask[:, 1:]  # (B, T-1)
            loss = (loss_per_pair * pair_mask).sum() / (pair_mask.sum() + 1e-8)
        else:
            loss = loss_per_pair.mean()
        
        return {
            'loss': loss,
            'velocity': velocity.detach(),
        }


def temporal_smoothness_loss(
    slots: torch.Tensor,
    loss_type: str = 'mse',
    normalize: bool = True,
) -> torch.Tensor:
    """
    Functional API for temporal smoothness loss.
    
    Args:
        slots: (B, T, K, D) slot representations
        loss_type: 'mse' or 'l1'
        normalize: Whether to normalize slots
        
    Returns:
        Scalar loss tensor
    """
    loss_fn = TemporalSmoothnessLoss(loss_type=loss_type, normalize=normalize)
    return loss_fn(slots)['loss']
