"""
Slot Memory Bank — 解决真实视频中的遮挡后重现 (P3) 和新物体出现 (P2)。

设计原则：
  - 推理时保留，不是训练辅助模块
  - SlotMemoryBank: 维护每个 slot 最近 M 帧的 active 表示，
    支持遮挡后 re-identification
  - reinit_empty_slots: 用未覆盖 patch 特征重初始化空 slot，
    支持新物体快速绑定
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Optional


class SlotMemoryBank:
    """
    为每个 slot 维护最近 M 帧的 active 表示（环形缓冲）。
    
    当 slot 被遮挡变空后重新出现时，从 memory 恢复最近的有效表示
    来初始化 SA，而非使用退化的空值。
    
    显存开销: K × M × D × 4 bytes ≈ 15 × 10 × 128 × 4 = 76.8 KB（可忽略）
    
    Args:
        num_slots: slot 数量 K
        slot_dim: slot 维度 D
        memory_len: 环形缓冲长度 M
        mass_threshold: 低于此值视为空 slot
    """
    
    def __init__(
        self,
        num_slots: int,
        slot_dim: int,
        memory_len: int = 10,
        mass_threshold: float = 0.05,
    ):
        self.K = num_slots
        self.D = slot_dim
        self.M = memory_len
        self.threshold = mass_threshold
        
        self.memory: Optional[torch.Tensor] = None   # (B, K, M, D)
        self.valid: Optional[torch.Tensor] = None     # (B, K, M) bool
        self.ptr: Optional[torch.Tensor] = None       # (B, K) long
    
    def reset(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32):
        """每个视频/batch 开始时重置。"""
        self.memory = torch.zeros(batch_size, self.K, self.M, self.D, device=device, dtype=dtype)
        self.valid = torch.zeros(batch_size, self.K, self.M, device=device, dtype=torch.bool)
        self.ptr = torch.zeros(batch_size, self.K, device=device, dtype=torch.long)
    
    @torch.no_grad()
    def update(self, slots: torch.Tensor, mass: torch.Tensor):
        """
        写入 active slot 的表示到环形缓冲。
        
        Args:
            slots: (B, K, D) 当前帧的 slot 表示
            mass: (B, K) 当前帧的 attention mass
        """
        active = mass > self.threshold  # (B, K)
        B, K = active.shape
        
        for b in range(B):
            active_indices = active[b].nonzero(as_tuple=True)[0]
            for k in active_indices:
                k = k.item()
                idx = self.ptr[b, k].item() % self.M
                self.memory[b, k, idx] = slots[b, k].detach()
                self.valid[b, k, idx] = True
                self.ptr[b, k] = (self.ptr[b, k] + 1) % self.M
    
    @torch.no_grad()
    def try_recover(
        self,
        empty_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        尝试从 memory 恢复空 slot。
        
        Args:
            empty_mask: (B, K) 哪些 slot 是空的
            
        Returns:
            recovered_slots: (B, K, D) 恢复的表示（未恢复的位置为 0）
            recovered_mask: (B, K) 哪些 slot 成功恢复
        """
        B, K = empty_mask.shape
        device = self.memory.device
        dtype = self.memory.dtype
        
        recovered_slots = torch.zeros(B, K, self.D, device=device, dtype=dtype)
        recovered_mask = torch.zeros(B, K, device=device, dtype=torch.bool)
        
        for b in range(B):
            empty_indices = empty_mask[b].nonzero(as_tuple=True)[0]
            for k in empty_indices:
                k = k.item()
                valid_k = self.valid[b, k]  # (M,)
                if not valid_k.any():
                    continue
                
                # 从最近的记忆开始找
                latest_ptr = (self.ptr[b, k].item() - 1) % self.M
                for offset in range(self.M):
                    idx = (latest_ptr - offset) % self.M
                    if valid_k[idx]:
                        recovered_slots[b, k] = self.memory[b, k, idx]
                        recovered_mask[b, k] = True
                        break
        
        return recovered_slots, recovered_mask


def reinit_empty_slots(
    init_slots: torch.Tensor,
    empty_mask: torch.Tensor,
    features: torch.Tensor,
    prev_attn: Optional[torch.Tensor],
    uncovered_threshold: float = 0.1,
) -> torch.Tensor:
    """
    用当前帧的"未覆盖区域"特征重初始化空 slot。
    
    解决新物体出现时空 slot 初始值差的问题。
    未覆盖区域 = 上一帧所有 slot 的 max attention 都低于阈值的 patch。
    
    Args:
        init_slots: (B, K, D) 当前 slot 初始化值（将被就地修改）
        empty_mask: (B, K) 需要重初始化的空 slot
        features: (B, N, D) 当前帧的 adapted features
        prev_attn: (B, K, N) 上一帧的 attention map（可能为 None）
        uncovered_threshold: patch 最大关注度低于此值视为未覆盖
        
    Returns:
        init_slots: (B, K, D) 更新后的初始化值
    """
    if not empty_mask.any() or prev_attn is None:
        return init_slots
    
    B, N, D = features.shape
    
    # 每个 patch 被关注的最大强度
    max_attn_per_patch = prev_attn.max(dim=1).values  # (B, N)
    uncovered = (max_attn_per_patch < uncovered_threshold)  # (B, N)
    
    for b in range(B):
        n_unc = uncovered[b].sum().item()
        if n_unc < 1 or not empty_mask[b].any():
            continue
        
        # 未覆盖 patch 的平均特征
        unc_feat = features[b][uncovered[b]].mean(dim=0)  # (D,)
        
        # 写入所有 empty slot
        empty_indices = empty_mask[b].nonzero(as_tuple=True)[0]
        for k in empty_indices:
            init_slots[b, k] = unc_feat
    
    return init_slots
