"""
Deformation Module for Canonical + Deformation Framework.

将canonical slot表示与运动特征结合，生成每帧的slot预测。

两种实现：
1. MLP Residual: delta = MLP(concat(canonical, motion)), s_hat = canonical + delta
2. FiLM/AdaLN: gamma, beta = MLP(motion), s_hat = gamma * canonical + beta
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Literal, Optional


class MLPResidualDeformation(nn.Module):
    """
    MLP Residual Deformation.
    
    Predicts a residual delta from canonical slot and motion features,
    then adds it to the canonical representation.
    
    公式:
        delta = MLP(concat(canonical, motion_features))
        s_hat = canonical + delta
    
    Args:
        canonical_dim: Dimension of canonical slot (D_s)
        motion_dim: Dimension of motion features (2*D_v for XT+YT)
        hidden_dim: Hidden dimension of MLP
        num_layers: Number of MLP layers
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        canonical_dim: int,
        motion_dim: int,
        hidden_dim: Optional[int] = None,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.canonical_dim = canonical_dim
        self.motion_dim = motion_dim
        hidden_dim = hidden_dim or canonical_dim * 2
        
        input_dim = canonical_dim + motion_dim
        
        layers = []
        layers.append(nn.LayerNorm(input_dim))
        
        for i in range(num_layers):
            in_d = input_dim if i == 0 else hidden_dim
            out_d = hidden_dim if i < num_layers - 1 else canonical_dim
            
            layers.append(nn.Linear(in_d, out_d))
            if i < num_layers - 1:
                layers.append(nn.GELU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        
        self.mlp = nn.Sequential(*layers)
        
        # Initialize last layer to small values for stable training
        self._init_weights()
    
    def _init_weights(self):
        """Initialize last layer to near-zero for stable residual."""
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.1)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        canonical: torch.Tensor,
        motion_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply deformation to canonical slots.
        
        Args:
            canonical: (B, K, D_s) or (B, 1, K, D_s) canonical slot representation
            motion_features: (B, T, K, D_m) motion features from XT/YT
            
        Returns:
            s_hat: (B, T, K, D_s) deformed slot predictions
            delta: (B, T, K, D_s) residual deformations (for smoothness loss)
        """
        B, T, K, D_m = motion_features.shape
        
        # Ensure canonical has temporal dimension
        if canonical.dim() == 3:
            # (B, K, D_s) -> (B, 1, K, D_s) -> (B, T, K, D_s)
            canonical = canonical.unsqueeze(1).expand(B, T, K, -1)
        elif canonical.dim() == 4 and canonical.shape[1] == 1:
            # (B, 1, K, D_s) -> (B, T, K, D_s)
            canonical = canonical.expand(B, T, K, -1)
        
        # Concatenate canonical and motion features
        # (B, T, K, D_s + D_m)
        combined = torch.cat([canonical, motion_features], dim=-1)
        
        # Predict residual
        delta = self.mlp(combined)  # (B, T, K, D_s)
        
        # Add residual to canonical
        s_hat = canonical + delta  # (B, T, K, D_s)
        
        return s_hat, delta


class FiLMDeformation(nn.Module):
    """
    FiLM (Feature-wise Linear Modulation) Deformation.
    
    Uses Adaptive Layer Normalization (AdaLN) style conditioning,
    where motion features modulate the canonical representation.
    
    公式:
        gamma, beta = MLP(motion_features)
        s_hat = gamma * LayerNorm(canonical) + beta
    
    Args:
        canonical_dim: Dimension of canonical slot (D_s)
        motion_dim: Dimension of motion features (2*D_v for XT+YT)
        hidden_dim: Hidden dimension of MLP
        num_layers: Number of MLP layers
    """
    
    def __init__(
        self,
        canonical_dim: int,
        motion_dim: int,
        hidden_dim: Optional[int] = None,
        num_layers: int = 2,
    ):
        super().__init__()
        
        self.canonical_dim = canonical_dim
        self.motion_dim = motion_dim
        hidden_dim = hidden_dim or motion_dim
        
        # MLP to predict gamma and beta
        layers = []
        layers.append(nn.LayerNorm(motion_dim))
        
        for i in range(num_layers - 1):
            in_d = motion_dim if i == 0 else hidden_dim
            layers.append(nn.Linear(in_d, hidden_dim))
            layers.append(nn.GELU())
        
        self.feature_mlp = nn.Sequential(*layers)
        
        # Output heads for gamma and beta
        final_in = hidden_dim if num_layers > 1 else motion_dim
        self.gamma_head = nn.Linear(final_in, canonical_dim)
        self.beta_head = nn.Linear(final_in, canonical_dim)
        
        # LayerNorm for canonical
        self.norm = nn.LayerNorm(canonical_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize gamma to 1 and beta to 0 for identity initialization."""
        nn.init.zeros_(self.gamma_head.weight)
        nn.init.ones_(self.gamma_head.bias)   # gamma_head output = 0, then gamma = 1 + 0 = 1
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)
    
    def forward(
        self,
        canonical: torch.Tensor,
        motion_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply FiLM deformation to canonical slots.
        
        Args:
            canonical: (B, K, D_s) or (B, 1, K, D_s) canonical slot representation
            motion_features: (B, T, K, D_m) motion features from XT/YT
            
        Returns:
            s_hat: (B, T, K, D_s) deformed slot predictions
            modulation: (B, T, K, D_s) gamma * canonical (for analysis)
        """
        B, T, K, D_m = motion_features.shape
        
        # Ensure canonical has temporal dimension
        if canonical.dim() == 3:
            canonical = canonical.unsqueeze(1).expand(B, T, K, -1)
        elif canonical.dim() == 4 and canonical.shape[1] == 1:
            canonical = canonical.expand(B, T, K, -1)
        
        # Compute modulation parameters from motion features
        h = self.feature_mlp(motion_features)  # (B, T, K, hidden)
        gamma = self.gamma_head(h)  # (B, T, K, D_s)
        beta = self.beta_head(h)    # (B, T, K, D_s)
        
        # Make gamma centered around 1
        gamma = 1.0 + gamma
        
        # Apply FiLM modulation
        canonical_normed = self.norm(canonical)
        s_hat = gamma * canonical_normed + beta  # (B, T, K, D_s)
        
        # Return modulation for analysis (can be used for smoothness-like loss)
        modulation = gamma * canonical_normed
        
        return s_hat, modulation


class DeformationModule(nn.Module):
    """
    Unified Deformation Module supporting both MLP Residual and FiLM modes.
    
    Args:
        canonical_dim: Dimension of canonical slot
        motion_dim: Dimension of motion features
        deform_type: 'mlp' for MLP Residual, 'film' for FiLM/AdaLN
        hidden_dim: Hidden dimension
        num_layers: Number of layers
        dropout: Dropout rate (MLP only)
    """
    
    def __init__(
        self,
        canonical_dim: int,
        motion_dim: int,
        deform_type: Literal['mlp', 'film'] = 'mlp',
        hidden_dim: Optional[int] = None,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        
        self.deform_type = deform_type
        
        if deform_type == 'mlp':
            self.deformer = MLPResidualDeformation(
                canonical_dim=canonical_dim,
                motion_dim=motion_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
            )
        elif deform_type == 'film':
            self.deformer = FiLMDeformation(
                canonical_dim=canonical_dim,
                motion_dim=motion_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
            )
        else:
            raise ValueError(f"Unknown deform_type: {deform_type}. Use 'mlp' or 'film'")
    
    def forward(
        self,
        canonical: torch.Tensor,
        motion_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply deformation.
        
        Args:
            canonical: (B, K, D_s) canonical slots
            motion_features: (B, T, K, D_m) motion features
            
        Returns:
            s_hat: (B, T, K, D_s) deformed predictions
            aux: (B, T, K, D_s) auxiliary output (delta for MLP, modulation for FiLM)
        """
        return self.deformer(canonical, motion_features)