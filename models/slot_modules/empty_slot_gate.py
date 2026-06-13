"""
Empty Slot Gate Module.

根据slot attention覆盖率判断slot是否为空，用于：
1. 过滤空slot不参与loss计算
2. 在对齐时忽略空slot

有效性定义:
    e_k_t = attn_aligned.sum(dim=-1)  # slot覆盖多少像素
    mask = (e_k_t > tau_e)             # 低于阈值认为是空slot
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional


class EmptySlotGate(nn.Module):
    """
    Gate for identifying and masking empty slots.
    
    A slot is considered "empty" if its attention coverage (sum of attention
    weights across all patches) is below a threshold.
    
    Args:
        threshold: Minimum attention coverage to be considered valid (tau_e)
        learnable: Whether to make threshold learnable
        soft_gate: If True, use soft sigmoid gating instead of hard threshold
        temperature: Temperature for soft gating
    """
    
    def __init__(
        self,
        threshold: float = 0.1,
        learnable: bool = False,
        soft_gate: bool = False,
        temperature: float = 1.0,
    ):
        super().__init__()
        
        self.soft_gate = soft_gate
        self.temperature = temperature
        
        if learnable:
            self.threshold = nn.Parameter(torch.tensor(threshold))
        else:
            self.register_buffer('threshold', torch.tensor(threshold))
    
    def compute_coverage(self, attention: torch.Tensor) -> torch.Tensor:
        """
        Compute attention coverage for each slot.
        
        Args:
            attention: (B, T, K, N) or (B, K, N) slot attention weights
            
        Returns:
            coverage: (B, T, K) or (B, K) sum of attention per slot
        """
        # Sum over patches (last dimension)
        coverage = attention.sum(dim=-1)
        return coverage
    
    def forward(
        self,
        attention: torch.Tensor,
        return_coverage: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Compute slot validity mask.
        
        Args:
            attention: (B, T, K, N) or (B, K, N) slot attention weights
            return_coverage: Whether to return coverage values
            
        Returns:
            mask: (B, T, K) or (B, K) boolean/float mask (True = valid slot)
            coverage: (B, T, K) or (B, K) coverage values (if requested)
        """
        coverage = self.compute_coverage(attention)
        
        if self.soft_gate:
            # Soft sigmoid gating
            mask = torch.sigmoid((coverage - self.threshold) / self.temperature)
        else:
            # Hard threshold
            mask = (coverage > self.threshold).float()
        
        if return_coverage:
            return mask, coverage
        return mask, None
    
    def apply_mask(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        dim: int = -2,
    ) -> torch.Tensor:
        """
        Apply mask to values by zeroing out invalid entries.
        
        Args:
            values: Tensor to mask
            mask: (B, T, K) or (B, K) mask
            dim: Dimension corresponding to K in values
            
        Returns:
            Masked values (invalid entries zeroed)
        """
        # Expand mask to match values shape
        while mask.dim() < values.dim():
            mask = mask.unsqueeze(-1)
        
        return values * mask
    
    def masked_mean(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        dim: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Compute mean over valid entries only.
        
        Args:
            values: Values to average
            mask: Validity mask
            dim: Dimension(s) to average over
            
        Returns:
            Masked mean
        """
        # Expand mask
        while mask.dim() < values.dim():
            mask = mask.unsqueeze(-1)
        
        masked_sum = (values * mask).sum(dim=dim)
        mask_sum = mask.sum(dim=dim).clamp(min=1e-8)
        
        return masked_sum / mask_sum


def compute_slot_mask(
    attention: torch.Tensor,
    threshold: float = 0.1,
) -> torch.Tensor:
    """
    Functional API for computing slot mask.
    
    Args:
        attention: (B, T, K, N) slot attention
        threshold: Coverage threshold
        
    Returns:
        mask: (B, T, K) boolean mask
    """
    coverage = attention.sum(dim=-1)  # (B, T, K)
    mask = (coverage > threshold).float()
    return mask
