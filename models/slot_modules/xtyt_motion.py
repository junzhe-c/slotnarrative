"""
XT/YT Motion Feature Extraction.

从视觉特征中提取时空轨迹特征，用于建模物体运动。

XT: 沿Y方向用slot attention加权聚合，捕捉水平运动轨迹
YT: 沿X方向用slot attention加权聚合，捕捉垂直运动轨迹

关键改进：使用slot-aware加权聚合，避免多物体混叠。
每个slot只聚合它关注区域的特征，而不是全局mean。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class XTYTMotionFeatures(nn.Module):
    """
    Extract XT/YT motion features using slot-aware weighted aggregation.
    
    关键区别于简单mean pooling:
    - 每个slot k 有自己的 XT/YT 特征
    - 使用该slot的attention权重做加权平均，避免多物体混叠
    
    For each slot k at time t:
        XT特征 (沿Y加权聚合):
            F_k^XT[t, x] = Σ_y A_k[t, y, x] * F[t, y, x, :] / Σ_y A_k[t, y, x]
            然后沿X方向用marginalized attention加权: u_k^XT = Σ_x w_k(x) * F_k^XT[x]
        
        YT特征 (沿X加权聚合):
            F_k^YT[t, y] = Σ_x A_k[t, y, x] * F[t, y, x, :] / Σ_x A_k[t, y, x]  
            然后沿Y方向用marginalized attention加权: u_k^YT = Σ_y w_k(y) * F_k^YT[y]
    
    Args:
        feature_dim: Dimension of input features (C)
    """
    
    def __init__(self, feature_dim: int):
        super().__init__()
        self.feature_dim = feature_dim
    
    def forward(
        self,
        features: torch.Tensor,
        attention: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract XT/YT motion features with slot-aware weighted aggregation.
        
        Args:
            features: (B, T, N, D) vision features where N = H * W
            attention: (B, T, K, N) slot attention weights (after alignment)
            
        Returns:
            motion_features: (B, T, K, 2*D) concatenated XT and YT features
        """
        B, T, N, D = features.shape
        K = attention.shape[2]
        H = W = int(N ** 0.5)
        
        assert H * W == N, f"Features must be square, got N={N}"
        
        # Reshape to spatial: (B, T, H, W, D)
        F_map = features.view(B, T, H, W, D)
        
        # Reshape attention to spatial: (B, T, K, H, W)
        A_map = attention.view(B, T, K, H, W)
        
        # ========== XT Features (Slot-aware weighted aggregation along Y) ==========
        # 对每个slot k，沿Y方向用attention加权聚合特征
        # F_k^XT[t, x] = Σ_y A_k[t, y, x] * F[t, y, x] / Σ_y A_k[t, y, x]
        
        # A_map: (B, T, K, H, W) - attention weight at each (y, x)
        # F_map: (B, T, H, W, D) - feature at each (y, x)
        
        # Step 1: Weighted sum along Y (height dimension)
        # weighted_sum_Y[b, t, k, x, d] = Σ_y A[b,t,k,y,x] * F[b,t,y,x,d]
        # einsum: (B,T,K,H,W) x (B,T,H,W,D) -> (B,T,K,W,D)
        weighted_sum_Y = torch.einsum('btkhw,bthwd->btkwd', A_map, F_map)
        
        # Step 2: Sum of weights along Y for normalization
        # sum_A_Y[b, t, k, x] = Σ_y A[b,t,k,y,x]
        sum_A_Y = A_map.sum(dim=3)  # (B, T, K, W)
        
        # Step 3: Normalized weighted average -> slot-specific XT slice
        # F_k^XT: (B, T, K, W, D)
        F_XT_k = weighted_sum_Y / (sum_A_Y.unsqueeze(-1) + 1e-8)
        
        # Step 4: Final aggregation along X using marginalized attention
        # w_k(x) = Σ_y A_k(y, x) normalized -> sum_A_Y normalized
        w_XT = sum_A_Y / (sum_A_Y.sum(dim=-1, keepdim=True) + 1e-8)  # (B, T, K, W)
        
        # u_k^XT = Σ_x w_k(x) * F_k^XT[x] -> (B, T, K, D)
        u_XT = torch.einsum('btkw,btkwd->btkd', w_XT, F_XT_k)
        
        # ========== YT Features (Slot-aware weighted aggregation along X) ==========
        # 对每个slot k，沿X方向用attention加权聚合特征
        # F_k^YT[t, y] = Σ_x A_k[t, y, x] * F[t, y, x] / Σ_x A_k[t, y, x]
        
        # Step 1: Weighted sum along X (width dimension)
        # weighted_sum_X[b, t, k, y, d] = Σ_x A[b,t,k,y,x] * F[b,t,y,x,d]
        # einsum: (B,T,K,H,W) x (B,T,H,W,D) -> (B,T,K,H,D)
        weighted_sum_X = torch.einsum('btkhw,bthwd->btkhd', A_map, F_map)
        
        # Step 2: Sum of weights along X for normalization
        # sum_A_X[b, t, k, y] = Σ_x A[b,t,k,y,x]
        sum_A_X = A_map.sum(dim=4)  # (B, T, K, H)
        
        # Step 3: Normalized weighted average -> slot-specific YT slice
        # F_k^YT: (B, T, K, H, D)
        F_YT_k = weighted_sum_X / (sum_A_X.unsqueeze(-1) + 1e-8)
        
        # Step 4: Final aggregation along Y using marginalized attention
        # w̃_k(y) = Σ_x A_k(y, x) normalized -> sum_A_X normalized
        w_YT = sum_A_X / (sum_A_X.sum(dim=-1, keepdim=True) + 1e-8)  # (B, T, K, H)
        
        # u_k^YT = Σ_y w̃_k(y) * F_k^YT[y] -> (B, T, K, D)
        u_YT = torch.einsum('btkh,btkhd->btkd', w_YT, F_YT_k)
        
        # Concatenate XT and YT features: (B, T, K, 2*D)
        motion_features = torch.cat([u_XT, u_YT], dim=-1)
        
        return motion_features


class XTYTMotionEncoder(nn.Module):
    """
    XT/YT Motion Encoder with optional projection.
    
    Extracts XT/YT features and optionally projects them to a different dimension.
    
    Args:
        feature_dim: Dimension of input features
        output_dim: Dimension of output motion features (default: 2 * feature_dim)
        use_projection: Whether to use a projection layer
    """
    
    def __init__(
        self,
        feature_dim: int,
        output_dim: Optional[int] = None,
        use_projection: bool = False,
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.raw_output_dim = 2 * feature_dim  # XT + YT concatenated
        self.output_dim = output_dim or self.raw_output_dim
        self.use_projection = use_projection
        
        # Core XT/YT extraction
        self.xtyt_features = XTYTMotionFeatures(feature_dim)
        
        # Optional projection
        if use_projection and self.output_dim != self.raw_output_dim:
            self.projection = nn.Sequential(
                nn.LayerNorm(self.raw_output_dim),
                nn.Linear(self.raw_output_dim, self.output_dim),
                nn.GELU(),
                nn.Linear(self.output_dim, self.output_dim),
            )
        else:
            self.projection = None
    
    def forward(
        self,
        features: torch.Tensor,
        attention: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract and optionally project XT/YT motion features.
        
        Args:
            features: (B, T, N, D) vision features
            attention: (B, T, K, N) aligned slot attention
            
        Returns:
            motion_features: (B, T, K, output_dim)
        """
        # Extract raw XT/YT features
        motion_features = self.xtyt_features(features, attention)
        
        # Optional projection
        if self.projection is not None:
            motion_features = self.projection(motion_features)
        
        return motion_features
