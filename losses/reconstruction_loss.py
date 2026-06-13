"""
Reconstruction Loss for Slot Video Encoder.

确保slots保留足够的视觉信息，防止信息坍塌（所有slot变成相同表示）。

原理：
    用decoder从slots重构原始视觉特征
    slots (B,T,K,D) → Decoder → reconstructed_features (B,T,N,D_v)
    Loss = ||reconstructed_features - original_features||²

为什么需要：
    - 没有reconstruction，slots可能只学到区分性特征而丢失重要视觉信息
    - 与SlotContrast互补：Contrast保证一致性，Reconstruction保证完整性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class ReconstructionLoss(nn.Module):
    """
    Feature reconstruction loss.
    
    Args:
        loss_type: 'mse', 'l1', or 'cosine'
        normalize: Whether to normalize features before computing loss
    """
    
    def __init__(
        self,
        loss_type: str = 'mse',
        normalize: bool = False,
    ):
        super().__init__()
        self.loss_type = loss_type.lower()
        self.normalize = normalize
        
        if self.loss_type not in ['mse', 'l1', 'cosine']:
            raise ValueError(f"Unknown loss type: {loss_type}. Choose from 'mse', 'l1', 'cosine'")
    
    def forward(
        self,
        reconstructed: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute reconstruction loss.
        
        Args:
            reconstructed: (B, T, N, D) decoded features from slots
            target: (B, T, N, D) original vision encoder features
            mask: (B, T) optional validity mask for frames
            
        Returns:
            Dict containing:
                - 'loss': scalar loss value
                - 'loss_per_frame': (B, T) loss for each frame
        """
        if self.normalize:
            reconstructed = F.normalize(reconstructed, dim=-1)
            target = F.normalize(target, dim=-1)
        
        if self.loss_type == 'mse':
            # Mean squared error
            loss_per_element = F.mse_loss(reconstructed, target, reduction='none')
            loss_per_frame = loss_per_element.mean(dim=(-2, -1))  # (B, T)
            
        elif self.loss_type == 'l1':
            # L1 / MAE loss
            loss_per_element = F.l1_loss(reconstructed, target, reduction='none')
            loss_per_frame = loss_per_element.mean(dim=(-2, -1))  # (B, T)
            
        elif self.loss_type == 'cosine':
            # Cosine similarity loss: 1 - cos_sim
            B, T, N, D = reconstructed.shape
            
            reconstructed_flat = reconstructed.reshape(-1, D)
            target_flat = target.reshape(-1, D)
            
            cos_sim = F.cosine_similarity(reconstructed_flat, target_flat, dim=-1)
            loss_per_element = 1 - cos_sim
            loss_per_frame = loss_per_element.reshape(B, T, N).mean(dim=-1)  # (B, T)
        
        # Apply mask if provided
        if mask is not None:
            loss = (loss_per_frame * mask).sum() / (mask.sum() + 1e-8)
        else:
            loss = loss_per_frame.mean()
        
        return {
            'loss': loss,
            'loss_per_frame': loss_per_frame.detach(),
        }


def reconstruction_loss(
    reconstructed: torch.Tensor,
    target: torch.Tensor,
    loss_type: str = 'mse',
    normalize: bool = False,
) -> torch.Tensor:
    """
    Functional API for reconstruction loss.
    
    Args:
        reconstructed: (B, T, N, D) decoded features
        target: (B, T, N, D) original features
        loss_type: 'mse', 'l1', or 'cosine'
        normalize: Whether to normalize features
        
    Returns:
        Scalar loss tensor
    """
    loss_fn = ReconstructionLoss(loss_type=loss_type, normalize=normalize)
    return loss_fn(reconstructed, target)['loss']
