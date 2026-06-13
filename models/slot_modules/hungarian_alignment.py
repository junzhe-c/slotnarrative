"""
Hungarian Alignment for Slot Matching.

⚠️ DEPRECATED: Use SinkhornAligner from sinkhorn_alignment.py instead.
   SinkhornAligner is GPU-batched, differentiable, and ~10x faster.
   This file is kept for backward compatibility and ablation experiments.

对齐相邻帧的slot表示，使得同一物体在不同帧中对应相同的slot索引。

方法：
    1. 计算 slots_{t-1} 和 slots_t 之间的cosine similarity矩阵
    2. 使用Hungarian算法找到最优匹配
    3. 根据匹配结果重排 slots_t 和 attn_t
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from scipy.optimize import linear_sum_assignment


def hungarian_match_batch(
    slots_prev: torch.Tensor,
    slots_curr: torch.Tensor,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Batch Hungarian matching using cosine similarity.
    
    Args:
        slots_prev: (B, K, D) slots from previous frame
        slots_curr: (B, K, D) slots from current frame
        normalize: Whether to L2-normalize before computing similarity
        
    Returns:
        perm: (B, K) permutation indices to reorder slots_curr to match slots_prev
    """
    B, K, D = slots_prev.shape
    device = slots_prev.device
    
    # Normalize if needed
    if normalize:
        slots_prev = F.normalize(slots_prev, dim=-1)
        slots_curr = F.normalize(slots_curr, dim=-1)
    
    # Compute cosine similarity: (B, K, K)
    # sim[b, i, j] = similarity between slots_prev[b, i] and slots_curr[b, j]
    sim_matrix = torch.bmm(slots_prev, slots_curr.transpose(1, 2))
    
    # Convert to cost matrix (higher similarity = lower cost)
    cost_matrix = 1.0 - sim_matrix  # (B, K, K)
    
    # Apply Hungarian algorithm per batch
    perm = torch.zeros(B, K, dtype=torch.long, device=device)
    cost_np = cost_matrix.detach().cpu().numpy()
    
    for b in range(B):
        row_ind, col_ind = linear_sum_assignment(cost_np[b])
        perm[b] = torch.from_numpy(col_ind).to(device)
    
    return perm


def apply_permutation(
    tensor: torch.Tensor,
    perm: torch.Tensor,
    dim: int = 1,
) -> torch.Tensor:
    """
    Apply permutation to tensor along specified dimension.
    
    Args:
        tensor: Input tensor
        perm: (B, K) permutation indices
        dim: Dimension to permute (default: 1, assuming (B, K, ...))
        
    Returns:
        Permuted tensor
    """
    B = tensor.shape[0]
    
    # Expand perm to match tensor shape
    # For (B, K, D): perm needs to be (B, K, 1) and expanded to (B, K, D)
    # For (B, K, N): perm needs to be (B, K, 1) and expanded to (B, K, N)
    perm_expanded = perm.unsqueeze(-1)
    for _ in range(tensor.dim() - dim - 2):
        perm_expanded = perm_expanded.unsqueeze(-1)
    perm_expanded = perm_expanded.expand_as(tensor)
    
    return torch.gather(tensor, dim, perm_expanded)


class HungarianAligner(nn.Module):
    """
    Aligns slots across frames using Hungarian matching.
    
    For each frame t > 0, finds the optimal permutation that aligns
    slots_t with slots_{t-1} based on cosine similarity.
    
    Args:
        normalize: Whether to normalize slots before matching
    """
    
    def __init__(self, normalize: bool = True):
        super().__init__()
        self.normalize = normalize
    
    def forward(
        self,
        slots: torch.Tensor,
        attention: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Align slots across all frames.
        
        Args:
            slots: (B, T, K, D) slot representations
            attention: (B, T, K, N) optional attention maps to align together
            
        Returns:
            slots_aligned: (B, T, K, D) aligned slots
            attention_aligned: (B, T, K, N) aligned attention (if provided)
        """
        B, T, K, D = slots.shape
        device = slots.device
        
        # First frame stays unchanged
        slots_aligned = [slots[:, 0]]
        if attention is not None:
            attention_aligned = [attention[:, 0]]
        
        # Align subsequent frames to previous frame
        for t in range(1, T):
            slots_prev = slots_aligned[-1]  # Already aligned
            slots_curr = slots[:, t]
            
            # Find optimal permutation
            perm = hungarian_match_batch(
                slots_prev, slots_curr, 
                normalize=self.normalize
            )
            
            # Apply permutation to slots
            slots_t_aligned = apply_permutation(slots_curr, perm, dim=1)
            slots_aligned.append(slots_t_aligned)
            
            # Apply permutation to attention if provided
            if attention is not None:
                attn_t_aligned = apply_permutation(attention[:, t], perm, dim=1)
                attention_aligned.append(attn_t_aligned)
        
        # Stack back to (B, T, K, D)
        slots_aligned = torch.stack(slots_aligned, dim=1)
        
        if attention is not None:
            attention_aligned = torch.stack(attention_aligned, dim=1)
            return slots_aligned, attention_aligned
        
        return slots_aligned, None
    
    def align_pair(
        self,
        slots_prev: torch.Tensor,
        slots_curr: torch.Tensor,
        attention_curr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """
        Align a single pair of frames.
        
        Args:
            slots_prev: (B, K, D) reference slots
            slots_curr: (B, K, D) slots to align
            attention_curr: (B, K, N) optional attention to align
            
        Returns:
            slots_aligned: (B, K, D) aligned slots
            attention_aligned: (B, K, N) aligned attention (if provided)
            perm: (B, K) permutation indices
        """
        perm = hungarian_match_batch(
            slots_prev, slots_curr,
            normalize=self.normalize
        )
        
        slots_aligned = apply_permutation(slots_curr, perm, dim=1)
        
        if attention_curr is not None:
            attention_aligned = apply_permutation(attention_curr, perm, dim=1)
            return slots_aligned, attention_aligned, perm
        
        return slots_aligned, None, perm
