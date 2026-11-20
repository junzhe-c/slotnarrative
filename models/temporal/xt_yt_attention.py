"""
X-T and Y-T Spatiotemporal Attention for Video Features.

This module implements factorized spatiotemporal attention that operates on
X-T (horizontal-time) and Y-T (vertical-time) planes separately.

Key insight: Objects moving in videos create trajectories in X-T and Y-T planes.
By applying attention along these planes, we can explicitly model motion patterns.

Reference: Inspired by TimeSformer's divided space-time attention, but applied
to X-T and Y-T planes for explicit trajectory modeling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class XTAttention(nn.Module):
    """
    X-T (Horizontal-Time) Attention.
    
    For each Y position, attends across all (X, T) positions.
    This captures horizontal motion trajectories.
    
    Input: (B, T, H, W, D) patch features
    Operation: For each y in H, attend across (T × W) positions
    Output: (B, T, H, W, D) with horizontal trajectory information
    
    Args:
        dim: Feature dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
        qkv_bias: Whether to use bias in QKV projection
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
        qkv_bias: bool = False,
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, T, H, W, D) patch features
            
        Returns:
            (B, T, H, W, D) features with X-T attention applied
        """
        B, T, H, W, D = x.shape
        
        # Reshape for X-T attention: group by Y position
        # (B, T, H, W, D) -> (B, H, T, W, D) -> (B*H, T*W, D)
        x_xt = x.permute(0, 2, 1, 3, 4).reshape(B * H, T * W, D)
        
        # Apply attention
        x_norm = self.norm(x_xt)
        
        qkv = self.qkv(x_norm).reshape(B * H, T * W, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*H, num_heads, T*W, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention: (B*H, num_heads, T*W, T*W)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Output: (B*H, num_heads, T*W, head_dim) -> (B*H, T*W, D)
        out = (attn @ v).transpose(1, 2).reshape(B * H, T * W, D)
        out = self.proj(out)
        out = self.dropout(out)
        
        # Residual connection
        x_xt = x_xt + out
        
        # Reshape back: (B*H, T*W, D) -> (B, H, T, W, D) -> (B, T, H, W, D)
        x_out = x_xt.reshape(B, H, T, W, D).permute(0, 2, 1, 3, 4)
        
        return x_out


class YTAttention(nn.Module):
    """
    Y-T (Vertical-Time) Attention.
    
    For each X position, attends across all (Y, T) positions.
    This captures vertical motion trajectories.
    
    Input: (B, T, H, W, D) patch features
    Operation: For each x in W, attend across (T × H) positions
    Output: (B, T, H, W, D) with vertical trajectory information
    
    Args:
        dim: Feature dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
        qkv_bias: Whether to use bias in QKV projection
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
        qkv_bias: bool = False,
    ):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, T, H, W, D) patch features
            
        Returns:
            (B, T, H, W, D) features with Y-T attention applied
        """
        B, T, H, W, D = x.shape
        
        # Reshape for Y-T attention: group by X position
        # (B, T, H, W, D) -> (B, W, T, H, D) -> (B*W, T*H, D)
        x_yt = x.permute(0, 3, 1, 2, 4).reshape(B * W, T * H, D)
        
        # Apply attention
        x_norm = self.norm(x_yt)
        
        qkv = self.qkv(x_norm).reshape(B * W, T * H, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B*W, num_heads, T*H, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention: (B*W, num_heads, T*H, T*H)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Output: (B*W, num_heads, T*H, head_dim) -> (B*W, T*H, D)
        out = (attn @ v).transpose(1, 2).reshape(B * W, T * H, D)
        out = self.proj(out)
        out = self.dropout(out)
        
        # Residual connection
        x_yt = x_yt + out
        
        # Reshape back: (B*W, T*H, D) -> (B, W, T, H, D) -> (B, T, H, W, D)
        x_out = x_yt.reshape(B, W, T, H, D).permute(0, 2, 3, 1, 4)
        
        return x_out


class XTYTAttentionBlock(nn.Module):
    """
    Combined X-T and Y-T Attention Block.
    
    Applies X-T attention followed by Y-T attention, with a shared MLP.
    This captures both horizontal and vertical motion trajectories.
    
    Args:
        dim: Feature dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
        mlp_ratio: MLP hidden dimension ratio
        fusion: How to combine X-T and Y-T ('sequential', 'parallel', 'gated')
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        fusion: str = 'sequential',
    ):
        super().__init__()
        
        self.fusion = fusion
        
        self.xt_attn = XTAttention(dim, num_heads, dropout)
        self.yt_attn = YTAttention(dim, num_heads, dropout)
        
        if fusion == 'gated':
            # Learnable gate to combine X-T and Y-T
            self.gate = nn.Parameter(torch.ones(1) * 0.5)
        
        # Shared MLP
        mlp_hidden = int(dim * mlp_ratio)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )
        
        self._init_mlp()
    
    def _init_mlp(self):
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, T, H, W, D) patch features
            
        Returns:
            (B, T, H, W, D) features with X-T and Y-T attention applied
        """
        if self.fusion == 'sequential':
            # Apply X-T then Y-T sequentially
            x = self.xt_attn(x)
            x = self.yt_attn(x)
        
        elif self.fusion == 'parallel':
            # Apply X-T and Y-T in parallel, then average
            x_xt = self.xt_attn(x)
            x_yt = self.yt_attn(x)
            x = (x_xt + x_yt) / 2
        
        elif self.fusion == 'gated':
            # Apply X-T and Y-T with learned gating
            x_xt = self.xt_attn(x)
            x_yt = self.yt_attn(x)
            gate = torch.sigmoid(self.gate)
            x = gate * x_xt + (1 - gate) * x_yt
        
        else:
            raise ValueError(f"Unknown fusion type: {self.fusion}")
        
        # MLP with residual
        x = x + self.mlp(self.norm(x))
        
        return x


class SpatialAttention(nn.Module):
    """
    Standard spatial attention within each frame.
    
    For each time step, attends across all (H × W) positions.
    
    Args:
        dim: Feature dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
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
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, H, W, D)
        Returns:
            (B, T, H, W, D)
        """
        B, T, H, W, D = x.shape
        
        # Reshape: (B, T, H, W, D) -> (B*T, H*W, D)
        x_flat = x.reshape(B * T, H * W, D)
        
        x_norm = self.norm(x_flat)
        
        qkv = self.qkv(x_norm).reshape(B * T, H * W, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(B * T, H * W, D)
        out = self.proj(out)
        out = self.dropout(out)
        
        x_flat = x_flat + out
        
        return x_flat.reshape(B, T, H, W, D)


class XTYTEncoder(nn.Module):
    """
    X-T/Y-T Spatiotemporal Encoder.
    
    Stacks multiple X-T/Y-T attention blocks to learn spatiotemporal features.
    Optionally includes spatial attention for within-frame reasoning.
    
    Args:
        dim: Feature dimension
        num_layers: Number of X-T/Y-T blocks
        num_heads: Number of attention heads
        dropout: Dropout rate
        mlp_ratio: MLP hidden dimension ratio
        fusion: X-T/Y-T fusion type ('sequential', 'parallel', 'gated')
        include_spatial: Whether to include spatial attention
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        fusion: str = 'sequential',
        include_spatial: bool = False,
    ):
        super().__init__()
        
        self.layers = nn.ModuleList()
        
        for _ in range(num_layers):
            self.layers.append(
                XTYTAttentionBlock(
                    dim=dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    mlp_ratio=mlp_ratio,
                    fusion=fusion,
                )
            )
            
            if include_spatial:
                self.layers.append(SpatialAttention(dim, num_heads, dropout))
        
        self.norm = nn.LayerNorm(dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, T, H, W, D) patch features
            
        Returns:
            (B, T, H, W, D) enhanced features with spatiotemporal information
        """
        for layer in self.layers:
            x = layer(x)
        
        return self.norm(x)


class XTYTFeatureEncoder(nn.Module):
    """
    Complete X-T/Y-T Feature Encoder for video understanding.
    
    Takes flattened patch features (B, T, N, D) where N = H * W,
    applies X-T/Y-T attention, and returns enhanced features.
    
    This is designed to be inserted between the frozen vision encoder
    and Slot Attention in the SlotVideoEncoder pipeline.
    
    Args:
        dim: Feature dimension
        num_layers: Number of X-T/Y-T blocks
        num_heads: Number of attention heads  
        dropout: Dropout rate
        spatial_size: Spatial size (H, W) or single int for square
        mlp_ratio: MLP hidden dimension ratio
        fusion: X-T/Y-T fusion type
    """
    
    def __init__(
        self,
        dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.0,
        spatial_size: int = 27,  # For 384/14 = 27.4 ≈ 27
        mlp_ratio: float = 4.0,
        fusion: str = 'sequential',
    ):
        super().__init__()
        
        if isinstance(spatial_size, int):
            self.H = self.W = spatial_size
        else:
            self.H, self.W = spatial_size
        
        self.encoder = XTYTEncoder(
            dim=dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            mlp_ratio=mlp_ratio,
            fusion=fusion,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, T, N, D) flattened patch features where N = H * W
            
        Returns:
            (B, T, N, D) enhanced features
        """
        B, T, N, D = x.shape
        
        # Infer spatial dimensions
        H = self.H
        W = self.W
        
        # Handle case where N doesn't exactly match H*W
        if N != H * W:
            # Try to infer square spatial size
            sqrt_n = int(math.sqrt(N))
            if sqrt_n * sqrt_n == N:
                H = W = sqrt_n
            else:
                raise ValueError(f"Cannot reshape {N} patches to spatial grid. "
                               f"Expected {H}x{W}={H*W}, got {N}")
        
        # Reshape to spatial: (B, T, N, D) -> (B, T, H, W, D)
        x = x.reshape(B, T, H, W, D)
        
        # Apply X-T/Y-T encoder
        x = self.encoder(x)
        
        # Reshape back to flat: (B, T, H, W, D) -> (B, T, N, D)
        x = x.reshape(B, T, N, D)
        
        return x


def build_xtyt_encoder(config: dict) -> XTYTFeatureEncoder:
    """
    Build X-T/Y-T encoder from config.
    
    Args:
        config: Configuration dictionary with keys:
            - dim: Feature dimension
            - num_layers: Number of layers
            - num_heads: Number of attention heads
            - dropout: Dropout rate
            - spatial_size: Spatial size (H, W)
            - fusion: Fusion type
            
    Returns:
        XTYTFeatureEncoder instance
    """
    return XTYTFeatureEncoder(
        dim=config.get('dim', 256),
        num_layers=config.get('num_layers', 2),
        num_heads=config.get('num_heads', 8),
        dropout=config.get('dropout', 0.0),
        spatial_size=config.get('spatial_size', 27),
        mlp_ratio=config.get('mlp_ratio', 4.0),
        fusion=config.get('fusion', 'sequential'),
    )
