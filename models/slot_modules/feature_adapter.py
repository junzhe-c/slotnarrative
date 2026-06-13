"""
Shared feature processing modules.

FeatureAdapter: MLP that transforms frozen encoder features for slot attention.
PositionalEncoding: Learnable positional encoding for patch features.

These are shared across all encoder variants (CanonicalDeformation, Unified, etc.).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FeatureAdapter(nn.Module):
    """
    Feature adapter MLP g_ψ: LayerNorm → MLP (GELU) → LayerNorm on output.
    If hidden_dim is None, it defaults to input_dim (feat dim).
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: Optional[int] = None,
        num_layers: int = 2,
    ):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = input_dim
        
        layers = []
        layers.append(nn.LayerNorm(input_dim))
        
        if num_layers == 1:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.GELU())
            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, output_dim))
        
        layers.append(nn.LayerNorm(output_dim))
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class PositionalEncoding(nn.Module):
    """
    Learnable positional encoding for patch features.
    
    Supports dynamic sequence lengths via linear interpolation.
    
    Args:
        num_positions: Expected number of positions (e.g., num_patches)
        dim: Feature dimension
    """
    
    def __init__(self, num_positions: int, dim: int):
        super().__init__()
        self.encoding = nn.Parameter(torch.randn(1, num_positions, dim) * 0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[1]
        if N <= self.encoding.shape[1]:
            return x + self.encoding[:, :N, :]
        else:
            pos_enc = F.interpolate(
                self.encoding.permute(0, 2, 1), size=N, mode='linear', align_corners=False
            ).permute(0, 2, 1)
            return x + pos_enc
