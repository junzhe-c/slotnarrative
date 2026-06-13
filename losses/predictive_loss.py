"""
Predictive Loss for Slot Video Encoder.

让模型学到时序动态，能够从当前帧预测下一帧的slot表示。

原理：
    用一个predictor网络预测未来slot
    s^t → Predictor → predicted_s^{t+1}
    Loss = ||predicted_s^{t+1} - s^{t+1}||²

为什么需要：
    - 强制模型理解物体运动规律
    - 学到的表示包含动态信息，而不仅仅是静态外观
    - 对下游任务（如动作预测、物体追踪）有帮助
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class SlotPredictor(nn.Module):
    """
    MLP predictor for next-frame slot prediction.
    
    Takes current slot and predicts what it will look like in the next frame.
    
    Args:
        slot_dim: Dimension of slot representations
        hidden_dim: Hidden layer dimension (default: slot_dim * 2)
        num_layers: Number of MLP layers
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        slot_dim: int,
        hidden_dim: Optional[int] = None,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        hidden_dim = hidden_dim or slot_dim * 2
        
        layers = []
        in_dim = slot_dim
        
        for i in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        
        # Final layer projects back to slot_dim
        layers.append(nn.Linear(in_dim, slot_dim))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """
        Predict next-frame slots.
        
        Args:
            slots: (..., D) slots of any batch shape
            
        Returns:
            Predicted slots with same shape
        """
        return self.mlp(slots)


class PredictiveLoss(nn.Module):
    """
    Predictive loss for learning temporal dynamics.
    
    Trains a predictor to forecast next-frame slots from current-frame slots.
    This forces the model to learn motion patterns and dynamics.
    
    Args:
        slot_dim: Slot dimension
        hidden_dim: Predictor hidden dimension
        num_layers: Number of predictor layers
        loss_type: 'mse', 'l1', or 'cosine'
        detach_target: Whether to detach target (stop gradient to future slots)
    """
    
    def __init__(
        self,
        slot_dim: int,
        hidden_dim: Optional[int] = None,
        num_layers: int = 2,
        loss_type: str = 'mse',
        detach_target: bool = True,
    ):
        super().__init__()
        
        self.predictor = SlotPredictor(
            slot_dim=slot_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )
        self.loss_type = loss_type.lower()
        self.detach_target = detach_target
        
        if self.loss_type not in ['mse', 'l1', 'cosine']:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(
        self,
        slots: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute predictive loss.
        
        Args:
            slots: (B, T, K, D) slot representations
            mask: (B, T) optional validity mask
            
        Returns:
            Dict containing:
                - 'loss': scalar loss value
                - 'prediction_error': average prediction error (for monitoring)
        """
        B, T, K, D = slots.shape
        device = slots.device
        
        # Need at least 2 frames
        if T < 2:
            return {
                'loss': torch.tensor(0.0, device=device),
                'prediction_error': torch.tensor(0.0, device=device),
            }
        
        # Current slots (input to predictor)
        current_slots = slots[:, :-1]  # (B, T-1, K, D)
        
        # Next slots (target)
        next_slots = slots[:, 1:]  # (B, T-1, K, D)
        if self.detach_target:
            next_slots = next_slots.detach()
        
        # Predict next slots
        predicted_slots = self.predictor(current_slots)  # (B, T-1, K, D)
        
        # Compute loss
        if self.loss_type == 'mse':
            loss_per_element = F.mse_loss(predicted_slots, next_slots, reduction='none')
            loss_per_pair = loss_per_element.mean(dim=(-2, -1))  # (B, T-1)
            
        elif self.loss_type == 'l1':
            loss_per_element = F.l1_loss(predicted_slots, next_slots, reduction='none')
            loss_per_pair = loss_per_element.mean(dim=(-2, -1))  # (B, T-1)
            
        elif self.loss_type == 'cosine':
            # 1 - cosine_similarity
            predicted_flat = F.normalize(predicted_slots.reshape(-1, D), dim=-1)
            target_flat = F.normalize(next_slots.reshape(-1, D), dim=-1)
            cos_sim = (predicted_flat * target_flat).sum(dim=-1)
            loss_per_pair = (1 - cos_sim).reshape(B, T-1, K).mean(dim=-1)  # (B, T-1)
        
        # Compute prediction error for monitoring
        with torch.no_grad():
            pred_error = (predicted_slots - next_slots).norm(dim=-1).mean()
        
        # Apply mask if provided
        if mask is not None:
            pair_mask = mask[:, :-1] * mask[:, 1:]  # (B, T-1)
            loss = (loss_per_pair * pair_mask).sum() / (pair_mask.sum() + 1e-8)
        else:
            loss = loss_per_pair.mean()
        
        return {
            'loss': loss,
            'prediction_error': pred_error,
        }


def predictive_loss(
    slots: torch.Tensor,
    predictor: SlotPredictor,
    loss_type: str = 'mse',
    detach_target: bool = True,
) -> torch.Tensor:
    """
    Functional API for predictive loss (requires external predictor).
    
    Args:
        slots: (B, T, K, D) slot representations
        predictor: SlotPredictor module
        loss_type: 'mse', 'l1', or 'cosine'
        detach_target: Whether to detach target
        
    Returns:
        Scalar loss tensor
    """
    B, T, K, D = slots.shape
    
    if T < 2:
        return torch.tensor(0.0, device=slots.device)
    
    current_slots = slots[:, :-1]
    next_slots = slots[:, 1:]
    
    if detach_target:
        next_slots = next_slots.detach()
    
    predicted = predictor(current_slots)
    
    if loss_type == 'mse':
        return F.mse_loss(predicted, next_slots)
    elif loss_type == 'l1':
        return F.l1_loss(predicted, next_slots)
    elif loss_type == 'cosine':
        cos_sim = F.cosine_similarity(
            predicted.reshape(-1, D),
            next_slots.reshape(-1, D),
            dim=-1
        )
        return (1 - cos_sim).mean()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
