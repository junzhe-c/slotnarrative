"""
SlotContrast Loss for temporally consistent object-centric learning.

Based on official implementation:
https://github.com/slotcontrast/slotcontrast/blob/main/slotcontrast/losses.py

官方实现核心逻辑：
```python
def forward(self, slots, _):
    slots = nn.functional.normalize(slots, p=2.0, dim=-1)
    if self.batch_contrast:
        slots = slots.split(1)  # [1xTxKxD] * B
        slots = torch.cat(slots, dim=-2)  # [1, T, K*B, D]
    s1 = slots[:, :-1, :, :]
    s2 = slots[:, 1:, :, :]
    ss = torch.matmul(s1, s2.transpose(-2, -1)) / self.temperature
    B, T, S, D = ss.shape
    ss = ss.reshape(B * T, S, S)
    target = torch.eye(S).expand(B * T, S, S).to(ss.device)
    loss = self.criterion(ss, target)  # CrossEntropyLoss
    return loss
```

关键点：
1. 使用标准 nn.CrossEntropyLoss（分母包含正样本）
2. batch_contrast=True 时将 batch 合并到 slot 维度: [B,T,K,D] → [1,T,K*B,D]
3. target 是单位矩阵 (对角线上的slot是正样本)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class SlotContrastLoss(nn.Module):
    """
    Official SlotContrast Loss Implementation.
    
    严格按照官方代码实现。
    
    Args:
        temperature: 温度参数τ (默认0.1)
        batch_contrast: 是否使用batch级别对比
            - True (默认): 公式5，负样本来自batch内所有视频的所有slots
            - False: 公式4，负样本仅来自同一视频内的其他slots
        normalize: 是否L2归一化 (默认True)
        bidirectional: 忽略，保持接口兼容
    """
    
    def __init__(
        self,
        temperature: float = 0.1,
        batch_contrast: bool = True,
        normalize: bool = True,
        bidirectional: bool = True,  # 忽略，保持接口兼容
    ):
        super().__init__()
        self.temperature = temperature
        self.batch_contrast = batch_contrast
        self.normalize = normalize
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(
        self,
        slots: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        计算 Slot-Slot Contrastive Loss.

        Args:
            slots: Slot 表示 (B, T, K, D)
            mask: Optional bool/float tensor (B, T-1). True/1 means the pair
                (t, t+1) is valid for temporal contrast. False/0 means skip the
                positive rows for that sample and transition. This is used for
                scene-aware SlotContrast: do not contrast across hard cuts.

        Returns:
            Dict with loss / accuracy / valid_pair_rate.
        """
        B, T, K, D = slots.shape
        device = slots.device

        if T < 2:
            return {
                'loss': torch.tensor(0.0, device=device, requires_grad=True),
                'accuracy': torch.tensor(1.0, device=device),
                'valid_pair_rate': torch.tensor(0.0, device=device),
            }

        if mask is None:
            pair_valid = torch.ones(B, T - 1, device=device, dtype=torch.bool)
        else:
            pair_valid = mask.to(device=device)
            if pair_valid.dtype != torch.bool:
                pair_valid = pair_valid > 0
            if pair_valid.dim() == 1:
                pair_valid = pair_valid.unsqueeze(0).expand(B, -1)
            pair_valid = pair_valid[:, : T - 1]
            if pair_valid.shape != (B, T - 1):
                raise ValueError(f"mask must have shape (B,T-1); got {pair_valid.shape}, expected {(B, T-1)}")

        valid_pair_rate = pair_valid.float().mean()
        if pair_valid.sum() == 0:
            return {
                'loss': torch.tensor(0.0, device=device, requires_grad=True),
                'accuracy': torch.tensor(0.0, device=device),
                'valid_pair_rate': valid_pair_rate.detach(),
            }

        if self.normalize:
            slots = F.normalize(slots, p=2.0, dim=-1)

        if self.batch_contrast:
            # [B,T,K,D] -> [T, B*K, D]. Positives are same sample+slot across t,t+1.
            slots_bt = slots.permute(1, 0, 2, 3).reshape(T, B * K, D)
            s1 = slots_bt[:-1]  # (T-1, B*K, D)
            s2 = slots_bt[1:]   # (T-1, B*K, D)
            logits = torch.matmul(s1, s2.transpose(-2, -1)) / self.temperature  # (T-1,S,S)
            S = B * K
            labels = torch.arange(S, device=device).view(1, S).expand(T - 1, S)
            row_valid = pair_valid.unsqueeze(-1).expand(B, T - 1, K).permute(1, 0, 2).reshape(T - 1, S)

            loss_per_row = F.cross_entropy(
                logits.reshape((T - 1) * S, S),
                labels.reshape((T - 1) * S),
                reduction='none',
            ).reshape(T - 1, S)
            denom = row_valid.float().sum().clamp(min=1.0)
            loss = (loss_per_row * row_valid.float()).sum() / denom

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                acc = ((preds == labels) & row_valid).float().sum() / denom
        else:
            # Intra-video contrast: independent logits per sample and transition.
            s1 = slots[:, :-1]  # (B,T-1,K,D)
            s2 = slots[:, 1:]   # (B,T-1,K,D)
            logits = torch.matmul(s1, s2.transpose(-2, -1)) / self.temperature  # (B,T-1,K,K)
            labels = torch.arange(K, device=device).view(1, 1, K).expand(B, T - 1, K)
            row_valid = pair_valid.unsqueeze(-1).expand(B, T - 1, K)
            loss_per_row = F.cross_entropy(
                logits.reshape(B * (T - 1) * K, K),
                labels.reshape(B * (T - 1) * K),
                reduction='none',
            ).reshape(B, T - 1, K)
            denom = row_valid.float().sum().clamp(min=1.0)
            loss = (loss_per_row * row_valid.float()).sum() / denom

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                acc = ((preds == labels) & row_valid).float().sum() / denom

        return {
            'loss': loss,
            'accuracy': acc,
            'valid_pair_rate': valid_pair_rate.detach(),
            'loss_forward': loss,
        }


# =============================================================================
# 便捷别名 (保持向后兼容)
# =============================================================================

class IntraVideoSlotContrastLoss(SlotContrastLoss):
    """Intra-Video版本 (公式4)，负样本仅来自同一视频。"""
    def __init__(self, temperature: float = 0.1, normalize: bool = True, bidirectional: bool = True):
        super().__init__(temperature=temperature, batch_contrast=False, normalize=normalize)


class BatchVideoSlotContrastLoss(SlotContrastLoss):
    """Batch-Video版本 (公式5)，负样本来自整个batch。这是官方默认配置。"""
    def __init__(self, temperature: float = 0.1, normalize: bool = True, bidirectional: bool = True):
        super().__init__(temperature=temperature, batch_contrast=True, normalize=normalize)


class SlotContrastLossWithHardNegatives(BatchVideoSlotContrastLoss):
    """BatchVideoSlotContrastLoss的别名，保持向后兼容。"""
    def __init__(
        self,
        temperature: float = 0.1,
        normalize: bool = True,
        bidirectional: bool = True,
        num_hard_negatives: int = 0,
        hard_negative_weight: float = 0.5,
    ):
        super().__init__(temperature, normalize, bidirectional)


# =============================================================================
# 函数式API
# =============================================================================

def slot_contrast_loss(
    slots: torch.Tensor,
    temperature: float = 0.1,
    normalize: bool = True,
    bidirectional: bool = True,
    use_batch_negatives: bool = True,  # 默认改为True，与官方一致
) -> torch.Tensor:
    """函数式接口计算SlotContrast Loss."""
    loss_fn = SlotContrastLoss(
        temperature=temperature,
        batch_contrast=use_batch_negatives,
        normalize=normalize,
    )
    return loss_fn(slots)['loss']


def intra_video_slot_contrast_loss(slots: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Intra-video slot contrast loss (公式4)."""
    return SlotContrastLoss(temperature=temperature, batch_contrast=False)(slots)['loss']


def batch_video_slot_contrast_loss(slots: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Batch video slot contrast loss (公式5)."""
    return SlotContrastLoss(temperature=temperature, batch_contrast=True)(slots)['loss']
