"""
Two-Tier Presence & State Estimator (核心创新 2).

Stage 1 (Tier 1): Strong supervision on MOVi synthetic data with GT masks.
    Input: attention statistics + slot features
    Output: p_exist, p_visible per slot per frame
    Loss: BCE with GT labels derived from Hungarian-matched segmentation masks

Stage 2 (Tier 2): Multi-signal weak supervision on real video (to be added).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class AttentionStatistics(nn.Module):
    """
    Extract spatial statistics from attention maps.
    
    From each slot's attention map A_{t,k} ∈ R^N, extract:
        - centroid (c_x, c_y): 2d
        - mass (area): 1d
        - second moments (σ_x, σ_y, σ_xy): 3d
        - max attention: 1d
        - entropy: 1d
        - border touch (4 edges): 4d
    Total: 12d
    
    All computations are differentiable.
    """
    
    def __init__(self, spatial_size: int = 27, border_width: int = 1):
        """
        Args:
            spatial_size: H = W of the spatial grid (e.g., 27 for 384/14)
            border_width: number of edge rows/cols for border touch computation
        """
        super().__init__()
        self.spatial_size = spatial_size
        self.border_width = border_width
        
        # Pre-compute coordinate grids (registered as buffers, not parameters)
        # Coordinates normalized to [0, 1]
        ys = torch.linspace(0, 1, spatial_size)
        xs = torch.linspace(0, 1, spatial_size)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        
        # Flatten to (N,)
        self.register_buffer('grid_x', grid_x.reshape(-1))  # (N,)
        self.register_buffer('grid_y', grid_y.reshape(-1))  # (N,)
        
        # Pre-compute border masks
        border_mask_top = torch.zeros(spatial_size, spatial_size)
        border_mask_bottom = torch.zeros(spatial_size, spatial_size)
        border_mask_left = torch.zeros(spatial_size, spatial_size)
        border_mask_right = torch.zeros(spatial_size, spatial_size)
        
        border_mask_top[:border_width, :] = 1.0
        border_mask_bottom[-border_width:, :] = 1.0
        border_mask_left[:, :border_width] = 1.0
        border_mask_right[:, -border_width:] = 1.0
        
        self.register_buffer('border_top', border_mask_top.reshape(-1))
        self.register_buffer('border_bottom', border_mask_bottom.reshape(-1))
        self.register_buffer('border_left', border_mask_left.reshape(-1))
        self.register_buffer('border_right', border_mask_right.reshape(-1))
    
    def forward(
        self,
        attention: torch.Tensor,
        attention_slot_normalized: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Compute attention statistics.

        Args:
            attention: (B, T, K, N) PATCH-normalized attention maps
                (sum_n A_{k,n} = 1). Used for all probability-over-patches
                statistics: centroid, sigma, entropy, peak, border.
            attention_slot_normalized: (B, T, K, N) SLOT-normalized attention
                (sum_k A_{k,n} = 1). Used ONLY for mass computation, since
                "mass" is meaningful as "how much of the image this slot owns"
                — which requires slot competition.
                If None, falls back to using `attention` for mass, which
                makes mass a near-constant (~1/N) and should be avoided.

        Returns:
            stats: (B, T, K, 12) spatial statistics
        """
        B, T, K, N = attention.shape
        assert N == self.spatial_size ** 2, \
            f"Expected N={self.spatial_size**2}, got {N}"
        
        # Clamp for numerical stability
        attn = attention.clamp(min=1e-8)
        
        # --- Mass (area): use slot-normalized attention ---
        # Under patch-normalization sum_n attn = 1, so mass_raw ≈ 1 (constant).
        # Under slot-normalization sum_k attn = 1, so mass_raw = fraction of
        # total "slot attention mass" that slot k captures across patches,
        # which ranges [0, N] and correlates with the slot's spatial coverage.
        if attention_slot_normalized is not None:
            attn_sc = attention_slot_normalized.clamp(min=1e-8)
            mass_raw_for_mass = attn_sc.sum(dim=-1, keepdim=True)  # (B,T,K,1), [0, N]
        else:
            mass_raw_for_mass = attn.sum(dim=-1, keepdim=True)
        mass = mass_raw_for_mass / N  # normalized to [0, 1]

        # mass_raw kept at patch-normalized sum for stat denominators below.
        # Under patch-norm this is exactly 1, so it serves as the correct
        # normalizer for weighted averages of grid coordinates.
        mass_raw = attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        
        # --- Centroid ---
        # Weighted average of coordinates (use mass_raw for correct normalization)
        cx = (attn * self.grid_x).sum(dim=-1, keepdim=True) / mass_raw  # (B, T, K, 1)
        cy = (attn * self.grid_y).sum(dim=-1, keepdim=True) / mass_raw  # (B, T, K, 1)
        
        # --- Second moments (shape/scale) ---
        dx = self.grid_x.unsqueeze(0).unsqueeze(0).unsqueeze(0) - cx  # (B, T, K, N)
        dy = self.grid_y.unsqueeze(0).unsqueeze(0).unsqueeze(0) - cy  # (B, T, K, N)
        
        sigma_xx = (attn * dx * dx).sum(dim=-1, keepdim=True) / mass_raw
        sigma_yy = (attn * dy * dy).sum(dim=-1, keepdim=True) / mass_raw
        sigma_xy = (attn * dx * dy).sum(dim=-1, keepdim=True) / mass_raw
        
        # --- Max attention ---
        max_attn = attn.max(dim=-1, keepdim=True).values  # (B, T, K, 1)
        
        # --- Entropy ---
        # Note: attn is normalized over N within each slot, so use it directly
        # Need to renormalize to ensure valid probability distribution
        attn_norm = attn / attn.sum(dim=-1, keepdim=True)
        entropy = -(attn_norm * torch.log(attn_norm + 1e-10)).sum(dim=-1, keepdim=True)
        # Normalize entropy to [0, 1] by dividing by log(N)
        entropy = entropy / torch.log(torch.tensor(float(N), device=attn.device))
        
        # --- Border touch (4 edges), normalized by mass_raw ---
        border_top = (attn * self.border_top).sum(dim=-1, keepdim=True) / mass_raw
        border_bottom = (attn * self.border_bottom).sum(dim=-1, keepdim=True) / mass_raw
        border_left = (attn * self.border_left).sum(dim=-1, keepdim=True) / mass_raw
        border_right = (attn * self.border_right).sum(dim=-1, keepdim=True) / mass_raw
        
        # Concatenate all statistics
        stats = torch.cat([
            cx, cy,                                    # 2d: centroid
            mass,                                      # 1d: area
            sigma_xx, sigma_yy, sigma_xy,             # 3d: shape
            max_attn,                                  # 1d: confidence
            entropy,                                   # 1d: distribution
            border_top, border_bottom,                 # 4d: border touch
            border_left, border_right,
        ], dim=-1)  # (B, T, K, 12)
        
        return stats


class PresenceEstimator(nn.Module):
    """
    Presence & State Estimator.
    
    Stage 1 (Tier 1): Takes attention statistics + slot features, predicts:
        - p_exist: probability that the slot represents an existing object
        - p_visible: probability that the object is currently visible (not occluded)
    
    Architecture: MLP with residual connection.
    
    Args:
        slot_dim: dimension of slot vectors
        attn_stats_dim: dimension of attention statistics (default 12)
        hidden_dim: MLP hidden dimension
        state_embed_dim: dimension of state embedding output
    """
    
    def __init__(
        self,
        slot_dim: int = 64,
        attn_stats_dim: int = 12,
        hidden_dim: int = 128,
        state_embed_dim: int = 16,
    ):
        super().__init__()
        
        self.slot_dim = slot_dim
        self.attn_stats_dim = attn_stats_dim
        self.state_embed_dim = state_embed_dim
        
        input_dim = slot_dim + attn_stats_dim
        
        # Shared feature extraction
        self.feature_net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        
        # p_exist head
        self.exist_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        # p_visible head
        self.visible_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        # State embedding head (for downstream use)
        self.state_head = nn.Sequential(
            nn.Linear(hidden_dim, state_embed_dim),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # Initialize exist/visible heads with slight positive bias
        # so initial predictions are ~0.5 (sigmoid(0) = 0.5)
        nn.init.zeros_(self.exist_head[-1].bias)
        nn.init.zeros_(self.visible_head[-1].bias)
    
    def forward(
        self,
        slots: torch.Tensor,
        attn_stats: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            slots: (B, T, K, D) slot vectors
            attn_stats: (B, T, K, 12) attention statistics
            
        Returns:
            Dict with:
                - 'p_exist': (B, T, K) existence probability
                - 'p_visible': (B, T, K) visibility probability
                - 'p_reliable': (B, T, K) combined reliability score
                - 'state_embed': (B, T, K, D_state) state embedding
                - 'logits_exist': (B, T, K) raw logits for BCE loss
                - 'logits_visible': (B, T, K) raw logits for BCE loss
        """
        B, T, K, D = slots.shape
        
        # Concatenate inputs
        x = torch.cat([slots, attn_stats], dim=-1)  # (B, T, K, D + 12)
        
        # Shared features
        features = self.feature_net(x)  # (B, T, K, hidden_dim)
        
        # Predict existence and visibility
        logits_exist = self.exist_head(features).squeeze(-1)      # (B, T, K)
        logits_visible = self.visible_head(features).squeeze(-1)  # (B, T, K)
        
        p_exist = torch.sigmoid(logits_exist)
        p_visible = torch.sigmoid(logits_visible)
        
        # State embedding
        state_embed = self.state_head(features)  # (B, T, K, D_state)
        
        # Reliability score: exist * visible * (1 - normalized_entropy)
        # entropy is the 8th element (index 7) in attn_stats
        entropy = attn_stats[..., 7]  # (B, T, K), already in [0, 1]
        p_reliable = p_exist * p_visible * (1 - entropy)
        
        return {
            'p_exist': p_exist,
            'p_visible': p_visible,
            'p_reliable': p_reliable,
            'state_embed': state_embed,
            'logits_exist': logits_exist,
            'logits_visible': logits_visible,
        }


def build_presence_estimator(config: Dict) -> PresenceEstimator:
    """Build PresenceEstimator from config dict."""
    return PresenceEstimator(
        slot_dim=config.get('slot_dim', 64),
        attn_stats_dim=config.get('attn_stats_dim', 12),
        hidden_dim=config.get('hidden_dim', 128),
        state_embed_dim=config.get('state_embed_dim', 16),
    )