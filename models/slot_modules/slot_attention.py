"""
Slot Attention module.

Based on official SlotContrast implementation:
https://github.com/slotcontrast/slotcontrast/blob/main/slotcontrast/modules/groupers.py

Key points from official implementation:
1. Learned initialization (固定的，每个slot一个向量，不加噪声)
2. Attention: softmax over slots (dim=1), then normalize over features
3. GRU update
4. MLP with residual connection
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict


class SlotAttention(nn.Module):
    """
    Slot Attention mechanism (官方实现).
    
    Args:
        num_slots: Number of object slots
        input_dim: Dimension of input features
        slot_dim: Dimension of slot representations
        hidden_dim: Hidden dimension for MLP (default: 4 * slot_dim)
        num_iterations: Number of attention iterations
        epsilon: Small constant for numerical stability
        learned_init: Whether to use learned initialization (官方默认True)
        use_gru: Whether to use GRU update (官方默认True)
        use_mlp: Whether to use MLP refinement (官方默认True)
    """
    
    def __init__(
        self,
        num_slots: int = 8,
        input_dim: int = 768,
        slot_dim: int = 256,
        hidden_dim: Optional[int] = None,
        num_iterations: int = 3,
        epsilon: float = 1e-8,
        learned_init: bool = True,
        use_gru: bool = True,
        use_mlp: bool = True,
        init_mode: Optional[str] = None,
        shared_init_sigma: float = 1.0,
    ):
        super().__init__()

        self.num_slots = num_slots
        self.input_dim = input_dim
        self.slot_dim = slot_dim
        self.num_iterations = num_iterations
        self.epsilon = epsilon
        self.use_gru = use_gru
        self.use_mlp = use_mlp

        # ``init_mode`` overrides ``learned_init`` if provided.
        #   "learned_fixed":     per-slot learned vector, no noise (official)
        #   "learned_random":    learned mean + log_sigma per slot, sampled
        #   "shared_stochastic": one (mu, log_sigma) shared across all slots,
        #                        sampled per slot per call -> breaks the
        #                        slot-index -> spatial-block binding that
        #                        causes positional collapse on real video.
        if init_mode is None:
            init_mode = "learned_fixed" if learned_init else "learned_random"
        if init_mode not in {"learned_fixed", "learned_random", "shared_stochastic"}:
            raise ValueError(f"Unknown slot init_mode: {init_mode!r}")
        self.init_mode = init_mode
        self.learned_init = (init_mode == "learned_fixed")
        self.shared_init_sigma = float(shared_init_sigma)
        
        # Hidden dim default: 4 * slot_dim (官方默认)
        if hidden_dim is None:
            hidden_dim = 4 * slot_dim
        self.hidden_dim = hidden_dim
        
        # Layer normalization
        self.norm_features = nn.LayerNorm(input_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        
        # Linear projections for attention (官方: bias=False)
        # Q: from slots, K/V: from features
        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(input_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(input_dim, slot_dim, bias=False)
        
        # GRU for slot update (官方默认使用)
        if use_gru:
            self.gru = nn.GRUCell(input_size=slot_dim, hidden_size=slot_dim)
        else:
            self.gru = None
        
        # MLP for slot refinement with residual (官方: initial_layer_norm=True, residual=True)
        if use_mlp:
            self.mlp = nn.Sequential(
                nn.LayerNorm(slot_dim),
                nn.Linear(slot_dim, hidden_dim),
                nn.ReLU(inplace=True),  # 官方用ReLU
                nn.Linear(hidden_dim, slot_dim),
            )
        else:
            self.mlp = None
        
        # Slot initialization.
        if self.init_mode == "learned_fixed":
            # 官方实现: 每个slot一个 learned 向量, 不加噪声
            self.slot_mu = nn.Parameter(torch.zeros(1, num_slots, slot_dim))
            nn.init.normal_(self.slot_mu, std=slot_dim ** -0.5)
        elif self.init_mode == "learned_random":
            self.slot_mu = nn.Parameter(torch.zeros(1, 1, slot_dim))
            self.slot_log_sigma = nn.Parameter(torch.zeros(1, 1, slot_dim))
            nn.init.normal_(self.slot_mu, std=slot_dim ** -0.5)
            nn.init.constant_(self.slot_log_sigma, math.log(self.shared_init_sigma))
        elif self.init_mode == "shared_stochastic":
            # One (mu, log_sigma) shared by all slots; sampled per slot at every
            # call. Removes the slot-index <-> spatial-block anchoring that
            # appears with ``learned_fixed`` + 11 slots on real video.
            self.slot_mu = nn.Parameter(torch.zeros(1, 1, slot_dim))
            self.slot_log_sigma = nn.Parameter(torch.zeros(1, 1, slot_dim))
            nn.init.normal_(self.slot_mu, std=slot_dim ** -0.5)
            nn.init.constant_(self.slot_log_sigma, math.log(self.shared_init_sigma))
        
        # Scaling factor for attention
        self.scale = slot_dim ** -0.5
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        nn.init.xavier_uniform_(self.to_q.weight)
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.to_v.weight)
        
        if self.mlp is not None:
            for module in self.mlp:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
    
    def _init_slots(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        Initialize slot representations according to ``init_mode``.
        """
        if self.init_mode == "learned_fixed":
            slots = self.slot_mu.expand(batch_size, -1, -1)
            return slots.to(device=device, dtype=dtype)

        mu = self.slot_mu.expand(batch_size, self.num_slots, -1)
        sigma = F.softplus(self.slot_log_sigma).expand(batch_size, self.num_slots, -1)
        noise = torch.randn(
            batch_size, self.num_slots, self.slot_dim, device=device, dtype=dtype,
        )
        return (mu + sigma * noise).to(device=device, dtype=dtype)
    
    def step(
        self, 
        slots: torch.Tensor, 
        keys: torch.Tensor, 
        values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Perform one iteration of slot attention (官方实现).
        
        Args:
            slots: (B, K, D)
            keys: (B, N, D) 
            values: (B, N, D)
        
        Returns:
            slots: Updated slots (B, K, D)
            pre_norm_attn: Slot-competitive attention (B, K, N), sum over slots = 1.
                Used for object discovery / segmentation (argmax over slots).
            attn: Patch-normalized attention (B, K, N), sum over patches = 1.
                Used for value aggregation and observation extraction
                (correct semantics: probability distribution over patches per slot).
        """
        # Normalize slots
        slots_normalized = self.norm_slots(slots)
        
        # Compute queries
        queries = self.to_q(slots_normalized)  # (B, K, D)
        
        # Attention: dots = Q @ K^T
        dots = torch.einsum('bkd,bnd->bkn', queries, keys) * self.scale
        
        # Softmax over slots (dim=1) - slots竞争每个feature位置
        pre_norm_attn = torch.softmax(dots, dim=1)  # (B, K, N), sum_k=1
        
        # Normalize over features (官方: attn = attn / attn.sum(-1, keepdim=True))
        attn = pre_norm_attn + self.epsilon
        attn = attn / attn.sum(dim=-1, keepdim=True)  # (B, K, N), sum_n=1
        
        # Aggregate values
        updates = torch.einsum('bkn,bnd->bkd', attn, values)  # (B, K, D)
        
        # Update slots with GRU
        # 官方实现：GRU的hidden state使用normalized slots
        if self.gru is not None:
            updated_slots = self.gru(
                updates.flatten(0, 1),              # (B*K, D) - input
                slots_normalized.flatten(0, 1),     # (B*K, D) - hidden state (normalized)
            )
            slots = updated_slots.unflatten(0, slots.shape[:2])  # (B, K, D)
        else:
            slots = slots + updates
        
        # MLP refinement with residual
        if self.mlp is not None:
            slots = slots + self.mlp(slots)
        
        return slots, pre_norm_attn, attn
    
    def forward(
        self,
        inputs: torch.Tensor,
        slots: Optional[torch.Tensor] = None,
        num_iterations: Optional[int] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            inputs: Input features of shape (B, N, D_in)
            slots: Optional pre-initialized slots (B, K, D_slot)
            num_iterations: Override iteration count
            return_attention: Whether to return attention weights
            
        Returns:
            slots: Updated slot representations (B, K, D_slot)
            pre_norm_attn: Slot-competitive attention (B, K, N), sum_k=1.
                For object discovery / segmentation. None if return_attention=False.
            attn_normalized: Patch-normalized attention (B, K, N), sum_n=1.
                For observation extraction. None if return_attention=False.
        """
        B, N, _ = inputs.shape
        
        n_iters = num_iterations if num_iterations is not None else self.num_iterations
        
        # Normalize inputs and compute K, V (shared across iterations)
        features = self.norm_features(inputs)
        keys = self.to_k(features)    # (B, N, D)
        values = self.to_v(features)  # (B, N, D)
        
        # Initialize slots if not provided
        if slots is None:
            slots = self._init_slots(B, inputs.device, inputs.dtype)
        
        # Iterative refinement
        pre_norm_attn = None
        attn_normalized = None
        for _ in range(n_iters):
            slots, pre_norm_attn, attn_normalized = self.step(slots, keys, values)
        
        if return_attention:
            return slots, pre_norm_attn, attn_normalized
        return slots, None, None


class SlotAttentionEncoder(nn.Module):
    """
    Slot Attention encoder that processes visual features into object slots.
    
    This module wraps SlotAttention and handles:
    - Input projection (if input_dim != slot_dim)
    - Position encoding (optional)
    """
    
    def __init__(
        self,
        input_dim: int = 768,
        slot_dim: int = 256,
        num_slots: int = 8,
        hidden_dim: int = 512,
        num_iterations: int = 3,
        learned_init: bool = True,
        add_position_encoding: bool = False,
        num_positions: int = 196,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.slot_dim = slot_dim
        self.num_slots = num_slots
        self.add_position_encoding = add_position_encoding
        
        # Input projection if dimensions don't match
        if input_dim != slot_dim:
            self.input_proj = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, slot_dim),
                nn.LayerNorm(slot_dim),
            )
        else:
            self.input_proj = nn.LayerNorm(input_dim)
        
        # Optional position encoding
        if add_position_encoding:
            self.position_encoding = nn.Parameter(
                torch.randn(1, num_positions, slot_dim) * 0.02
            )
        
        # Slot Attention
        self.slot_attention = SlotAttention(
            num_slots=num_slots,
            input_dim=slot_dim,
            slot_dim=slot_dim,
            hidden_dim=hidden_dim,
            num_iterations=num_iterations,
            learned_init=learned_init,
        )
    
    def forward(
        self,
        features: torch.Tensor,
        slots: Optional[torch.Tensor] = None,
        num_iterations: Optional[int] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Encode visual features into object slots.
        
        Returns:
            slots: (B, K, D)
            pre_norm_attn: Slot-competitive attention (B, K, N), sum_k=1.
            attn_normalized: Patch-normalized attention (B, K, N), sum_n=1.
        """
        # Project input features
        x = self.input_proj(features)
        
        # Add position encoding
        if self.add_position_encoding:
            N = x.shape[1]
            if N <= self.position_encoding.shape[1]:
                x = x + self.position_encoding[:, :N, :]
            else:
                pos_enc = F.interpolate(
                    self.position_encoding.permute(0, 2, 1),
                    size=N,
                    mode='linear',
                    align_corners=False,
                ).permute(0, 2, 1)
                x = x + pos_enc
        
        # Apply Slot Attention
        slots, pre_norm_attn, attn_normalized = self.slot_attention(
            x, slots, num_iterations, return_attention)
        
        return slots, pre_norm_attn, attn_normalized