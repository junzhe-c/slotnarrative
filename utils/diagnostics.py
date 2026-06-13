"""
训练诊断工具

在训练中添加额外的诊断信息，帮助定位问题。
"""

import torch
import torch.nn.functional as F
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


def compute_slot_diagnostics(slots: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    计算 slot 表示的诊断信息。
    
    Args:
        slots: (B, T, K, D) slot representations
        
    Returns:
        Dict with diagnostic metrics
    """
    B, T, K, D = slots.shape
    device = slots.device
    
    # 1. Slot 间的相似度（检测 collapse）
    slots_norm = F.normalize(slots, dim=-1)
    slots_flat = slots_norm.reshape(B * T, K, D)
    
    # Cosine similarity matrix: (B*T, K, K)
    cos_sim = torch.bmm(slots_flat, slots_flat.transpose(1, 2))
    
    # 对角线（自己和自己）和非对角线（不同 slots）
    diag_mask = torch.eye(K, device=device, dtype=torch.bool)
    diag_sim = cos_sim[:, diag_mask].mean()  # 应该是 1.0
    
    off_diag_mask = ~diag_mask
    off_diag_sim = cos_sim[:, off_diag_mask].mean()  # 应该低，高表示 collapse
    
    # 2. Slot 表示的方差（检测多样性）
    slot_std = slots.std(dim=2).mean()  # slot 间的标准差
    
    # 3. 时间维度的变化（检测时序动态）
    temporal_diff = (slots[:, 1:] - slots[:, :-1]).norm(dim=-1).mean()
    
    # 4. 最大/最小相似度
    # 排除对角线后的最大相似度（越接近 1 越可能 collapse）
    cos_sim_no_diag = cos_sim.masked_fill(diag_mask.unsqueeze(0), -float('inf'))
    max_off_diag_sim = cos_sim_no_diag.max()
    
    return {
        'diag_sim': diag_sim,
        'off_diag_sim': off_diag_sim,
        'sim_gap': diag_sim - off_diag_sim,  # 应该大，小表示 collapse
        'slot_std': slot_std,
        'temporal_diff': temporal_diff,
        'max_off_diag_sim': max_off_diag_sim,
    }


def compute_contrast_diagnostics(
    similarity: torch.Tensor,
    K: int,
) -> Dict[str, torch.Tensor]:
    """
    计算对比学习的诊断信息。
    
    Args:
        similarity: (B*T, K, K) similarity matrix
        K: number of slots
        
    Returns:
        Dict with diagnostic metrics
    """
    device = similarity.device
    
    # 对角线（正样本）和非对角线（负样本）的相似度
    diag_mask = torch.eye(K, device=device, dtype=torch.bool)
    
    pos_sim = similarity.diagonal(dim1=-2, dim2=-1).mean()  # 正样本均值
    neg_sim = similarity[:, ~diag_mask].mean()  # 负样本均值
    
    # 正负样本的差距
    sim_gap = pos_sim - neg_sim
    
    # 正样本是否显著高于负样本（应该是）
    # 如果 gap 接近 0，说明模型没有学到区分
    
    return {
        'pos_sim': pos_sim,
        'neg_sim': neg_sim,
        'sim_gap': sim_gap,
    }


def log_diagnostics(
    slots: torch.Tensor,
    step: int,
    prefix: str = "DIAG",
):
    """
    记录诊断信息到日志。
    
    在训练循环中调用:
        log_diagnostics(slots, step)
    """
    with torch.no_grad():
        diag = compute_slot_diagnostics(slots)
        
        logger.info(
            f"[{prefix}] Step {step:06d} | "
            f"off_diag_sim={diag['off_diag_sim']:.4f} | "
            f"sim_gap={diag['sim_gap']:.4f} | "
            f"slot_std={diag['slot_std']:.4f} | "
            f"temporal_diff={diag['temporal_diff']:.4f} | "
            f"max_sim={diag['max_off_diag_sim']:.4f}"
        )
        
        # 警告：可能的 collapse
        if diag['off_diag_sim'] > 0.9:
            logger.warning(f"[{prefix}] POTENTIAL COLLAPSE: off_diag_sim={diag['off_diag_sim']:.4f} > 0.9")
        
        if diag['sim_gap'] < 0.1:
            logger.warning(f"[{prefix}] LOW DIVERSITY: sim_gap={diag['sim_gap']:.4f} < 0.1")


def check_slot_collapse(slots: torch.Tensor, threshold: float = 0.9) -> bool:
    """
    检查是否发生了 slot collapse。
    
    Args:
        slots: (B, T, K, D)
        threshold: 相似度阈值
        
    Returns:
        True if collapse detected
    """
    with torch.no_grad():
        diag = compute_slot_diagnostics(slots)
        return diag['off_diag_sim'].item() > threshold
