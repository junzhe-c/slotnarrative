"""
Temporal interaction layers for video slot representations.

These modules enable slots to exchange information across time,
learning temporal dynamics and maintaining consistency.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class ObjectTimeAttention(nn.Module):
    """
    Object-Time Interaction Layer.
    
    Allows slots to attend to other slots across time and space.
    Implements efficient attention over the (T, K) grid of slots.
    
    Args:
        dim: Slot dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
        attention_type: 'full', 'temporal_only', or 'factorized'
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        attention_type: str = 'full',
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.attention_type = attention_type
        
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        # Layer norms
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Attention projections
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        slots: torch.Tensor,
        temporal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            slots: Slot representations (B, T, K, D)
            temporal_mask: Optional mask for temporal attention
            
        Returns:
            Updated slots (B, T, K, D)
        """
        B, T, K, D = slots.shape
        
        # Reshape for attention: (B, T*K, D)
        x = slots.reshape(B, T * K, D)
        
        # Self-attention with residual
        x = x + self._attention(self.norm1(x), B, T, K, temporal_mask)
        
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        
        # Reshape back
        return x.reshape(B, T, K, D)
    
    def _attention(
        self,
        x: torch.Tensor,
        B: int,
        T: int,
        K: int,
        temporal_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute attention."""
        N = T * K  # Total number of tokens
        
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, D_head)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention scores
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        
        # Apply temporal mask if provided
        if temporal_mask is not None:
            attn = attn.masked_fill(temporal_mask.unsqueeze(1), float('-inf'))
        
        # Apply attention type specific masking
        if self.attention_type == 'temporal_only':
            # Each slot only attends to same slot index across time
            mask = self._create_temporal_only_mask(T, K, x.device)
            attn = attn.masked_fill(mask, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        out = (attn @ v).transpose(1, 2).reshape(B, N, self.dim)
        out = self.proj(out)
        out = self.dropout(out)
        
        return out
    
    def _create_temporal_only_mask(
        self,
        T: int,
        K: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Create mask that only allows attention within same slot index.
        
        Returns mask of shape (1, 1, T*K, T*K) where True means masked.
        """
        N = T * K
        mask = torch.ones(N, N, dtype=torch.bool, device=device)
        
        # Allow attention within same slot index
        for k in range(K):
            indices = torch.arange(k, N, K)  # All positions of slot k
            for i in indices:
                for j in indices:
                    mask[i, j] = False
        
        return mask.unsqueeze(0).unsqueeze(0)


class TemporalSlotAttention(nn.Module):
    """
    Temporal attention specifically for slot sequences.
    
    Each slot attends to its own history (same slot index across time).
    This encourages temporal consistency of object representations.
    
    Args:
        dim: Slot dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
    
    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            slots: (B, T, K, D)
            
        Returns:
            Updated slots (B, T, K, D)
        """
        B, T, K, D = slots.shape
        
        # Process each slot index independently
        # Reshape to (B*K, T, D) - treat each slot track as a sequence
        x = slots.permute(0, 2, 1, 3).reshape(B * K, T, D)
        
        # Apply attention
        x_norm = self.norm(x)
        
        qkv = self.qkv(x_norm).reshape(B * K, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(B * K, T, D)
        out = self.proj(out)
        out = self.dropout(out)
        
        # Residual
        x = x + out
        
        # Reshape back to (B, T, K, D)
        return x.reshape(B, K, T, D).permute(0, 2, 1, 3)


class ObjectInteraction(nn.Module):
    """
    Object interaction layer.
    
    Allows slots at the same timestep to interact with each other.
    This models object-object relationships within a frame.
    
    Args:
        dim: Slot dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
    
    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            slots: (B, T, K, D)
            
        Returns:
            Updated slots (B, T, K, D)
        """
        B, T, K, D = slots.shape
        
        # Process each timestep independently
        # Reshape to (B*T, K, D)
        x = slots.reshape(B * T, K, D)
        
        # Apply attention
        x_norm = self.norm(x)
        
        qkv = self.qkv(x_norm).reshape(B * T, K, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(B * T, K, D)
        out = self.proj(out)
        out = self.dropout(out)
        
        # Residual
        x = x + out
        
        # Reshape back to (B, T, K, D)
        return x.reshape(B, T, K, D)


class FactorizedObjectTimeLayer(nn.Module):
    """
    Factorized Object-Time interaction layer.
    
    Factorizes the full (T, K) attention into:
    1. Temporal attention (within each slot)
    2. Object attention (within each timestep)
    
    This is more efficient than full attention: O(T*K + T*K) vs O((T*K)^2)
    
    Args:
        dim: Slot dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.temporal_attn = TemporalSlotAttention(dim, num_heads, dropout)
        self.object_attn = ObjectInteraction(dim, num_heads, dropout)
        
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            slots: (B, T, K, D)
            
        Returns:
            Updated slots (B, T, K, D)
        """
        # Temporal attention (each slot attends to its history)
        slots = self.temporal_attn(slots)
        
        # Object attention (slots interact within each frame)
        slots = self.object_attn(slots)
        
        # MLP with residual
        slots = slots + self.mlp(self.norm(slots))
        
        return slots


class TemporalEncoder(nn.Module):
    """
    Stack of temporal interaction layers.
    
    Args:
        dim: Slot dimension
        num_layers: Number of interaction layers
        num_heads: Number of attention heads
        dropout: Dropout rate
        layer_type: 'full', 'factorized', 'temporal_only', 'temporal', 'object', or 'transformer'
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
        layer_type: str = 'factorized',
    ):
        super().__init__()
        
        self.layers = nn.ModuleList()
        
        for _ in range(num_layers):
            if layer_type == 'factorized':
                layer = FactorizedObjectTimeLayer(dim, num_heads, dropout)
            elif layer_type in ['full', 'transformer']:
                # 'transformer' 等价于 'full' - 标准Transformer层
                layer = ObjectTimeAttention(dim, num_heads, dropout, 'full')
            elif layer_type == 'temporal_only':
                layer = ObjectTimeAttention(dim, num_heads, dropout, 'temporal_only')
            elif layer_type == 'temporal':
                # 只有时序注意力
                layer = TemporalSlotAttention(dim, num_heads, dropout)
            elif layer_type == 'object':
                # 只有物体间注意力
                layer = ObjectInteraction(dim, num_heads, dropout)
            else:
                raise ValueError(f"Unknown layer_type: {layer_type}. "
                               f"Choose from: 'factorized', 'full', 'transformer', "
                               f"'temporal_only', 'temporal', 'object'")
            
            self.layers.append(layer)
        
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            slots: (B, T, K, D)
            
        Returns:
            Updated slots (B, T, K, D)
        """
        for layer in self.layers:
            slots = layer(slots)
        
        return self.norm(slots)
