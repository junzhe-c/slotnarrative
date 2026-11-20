"""
Multi-Source Trajectory Encoder (核心创新 1).

Step 1: Attention-stats only (12d → 36d with diffs → 1D causal conv → 64d).
Step 2: + Optical flow pooling (5d) → total 17d → 51d → 64d.
Step 3: + XT/YT profile statistics (8d) → total 25d → 75d → 64d.
Step 4: + Memory Bank + Presence Tier 2 (future).

Also includes TrajPredHead for L_traj_pred loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class CausalConv1D(nn.Module):
    """1D causal convolution: output at time t only depends on t and earlier."""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.padding = kernel_size - 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T) — channels-first temporal sequence
        Returns:
            (B, C_out, T) — same length, causally padded
        """
        x = F.pad(x, (self.padding, 0))  # left-pad only
        return self.conv(x)


class OpticalFlowPooling(nn.Module):
    """
    Compute per-slot optical flow features using SigLIP patch feature cosine matching.
    
    For each frame t (t >= 1), compute approximate flow by finding the best-matching
    patch in frame t-1 for each patch in frame t. Then pool flow vectors per-slot
    using attention maps.
    
    Output per slot per frame: 5d
        [mean_flow_x, mean_flow_y, flow_variance, flow_magnitude, frame_diff_energy]
    
    For t=0, output is zero-padded (no previous frame).
    
    Note: This module has NO learnable parameters. Flow is computed purely from
    SigLIP features and pooled using detached attention maps.
    
    Args:
        spatial_size: H = W of the patch grid (e.g., 27 for 384/14)
    """
    
    def __init__(self, spatial_size: int = 27):
        super().__init__()
        self.spatial_size = spatial_size
        self.output_dim = 5
        
        # Pre-compute coordinate grids (normalized to [0, 1])
        ys = torch.linspace(0, 1, spatial_size)
        xs = torch.linspace(0, 1, spatial_size)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        
        # (N, 2) coordinate array: each patch's (x, y) position
        coords = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)  # (N, 2)
        self.register_buffer('patch_coords', coords)
    
    def compute_patch_flow(
        self,
        features_curr: torch.Tensor,
        features_prev: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute approximate optical flow via SigLIP cosine matching.
        
        For each patch in frame t, find the most similar patch in frame t-1,
        then compute displacement = coord_matched - coord_curr.
        
        Args:
            features_curr: (B, N, D) SigLIP features at frame t
            features_prev: (B, N, D) SigLIP features at frame t-1
            
        Returns:
            flow: (B, N, 2) displacement vectors (dx, dy) in [0,1] normalized coords
        """
        # Normalize features for cosine similarity
        feat_curr_norm = F.normalize(features_curr, dim=-1)  # (B, N, D)
        feat_prev_norm = F.normalize(features_prev, dim=-1)  # (B, N, D)
        
        # Cosine similarity matrix: (B, N_curr, N_prev)
        sim = torch.bmm(feat_curr_norm, feat_prev_norm.transpose(1, 2))  # (B, N, N)
        
        # Find best match in previous frame for each current patch
        best_idx = sim.argmax(dim=-1)  # (B, N) indices into prev frame patches
        
        # Look up coordinates of matched patches
        matched_coords = self.patch_coords[best_idx]  # (B, N, 2)
        
        # Flow = matched_position - current_position
        curr_coords = self.patch_coords.unsqueeze(0).expand_as(matched_coords)  # (B, N, 2)
        flow = matched_coords - curr_coords  # (B, N, 2)
        
        return flow
    
    def compute_frame_diff_energy(
        self,
        features_curr: torch.Tensor,
        features_prev: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-patch feature difference energy (L2 norm of feature diff).
        Normalized by feature dimension to keep scale reasonable.
        
        Args:
            features_curr: (B, N, D) SigLIP features at frame t
            features_prev: (B, N, D) SigLIP features at frame t-1
            
        Returns:
            energy: (B, N) per-patch energy, normalized
        """
        diff = features_curr - features_prev  # (B, N, D)
        # Normalize by sqrt(D) to keep energy in reasonable range
        energy = diff.norm(dim=-1) / (features_curr.shape[-1] ** 0.5)  # (B, N)
        return energy
    
    def forward(
        self,
        vision_features: torch.Tensor,
        attention: torch.Tensor,
        scene_cut_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute per-slot optical flow features for all frames.
        
        Args:
            vision_features: (B, T, N, D) raw SigLIP features (NOT adapted).
                             Should be detached (no grad through flow computation).
            attention: (B, T, K, N) attention maps (already detached from SA)
            scene_cut_mask: (B, T-1) bool. Flow at frame t is zeroed when
                transition (t-1)->t is a hard cut.
            
        Returns:
            flow_stats: (B, T, K, 5) per-slot flow features
                [mean_flow_x, mean_flow_y, flow_variance, flow_magnitude, frame_diff_energy]
        """
        B, T, K, N = attention.shape
        device = attention.device

        cut_mask = None
        if scene_cut_mask is not None and scene_cut_mask.numel() > 0:
            cut_mask = scene_cut_mask.to(device=device, dtype=torch.bool)
            if cut_mask.dim() == 1:
                cut_mask = cut_mask.unsqueeze(0).expand(B, -1)
            cut_mask = cut_mask[:, : max(T - 1, 0)]
        
        flow_stats_list = []
        
        for t in range(T):
            if t == 0:
                # No previous frame: zero-pad
                flow_stats_list.append(torch.zeros(B, K, self.output_dim, device=device, dtype=attention.dtype))
                continue
            
            feat_curr = vision_features[:, t]    # (B, N, D)
            feat_prev = vision_features[:, t-1]  # (B, N, D)
            attn_t = attention[:, t]             # (B, K, N)
            
            # 1. Compute patch-level flow (no grad needed)
            with torch.no_grad():
                flow = self.compute_patch_flow(feat_curr, feat_prev)  # (B, N, 2)
                energy = self.compute_frame_diff_energy(feat_curr, feat_prev)  # (B, N)
            
            # 2. Per-slot pooling using attention weights
            # Normalize attention for weighted average (handle near-zero mass)
            attn_sum = attn_t.sum(dim=-1, keepdim=True).clamp(min=1e-8)  # (B, K, 1)
            attn_norm = attn_t / attn_sum  # (B, K, N)
            
            # Mean flow per slot: (B, K, 2)
            flow_float = flow.to(attn_norm.dtype)
            mean_flow = torch.bmm(attn_norm, flow_float)  # (B, K, 2)
            mean_flow_x = mean_flow[..., 0:1]  # (B, K, 1)
            mean_flow_y = mean_flow[..., 1:2]  # (B, K, 1)
            
            # Flow variance per slot: E[||f - mean_f||^2]
            # = E[||f||^2] - ||E[f]||^2
            flow_sq = (flow_float ** 2).sum(dim=-1)  # (B, N)
            mean_flow_sq = torch.bmm(attn_norm, flow_sq.unsqueeze(-1)).squeeze(-1)  # (B, K)
            mean_flow_norm_sq = (mean_flow ** 2).sum(dim=-1)  # (B, K)
            flow_var = (mean_flow_sq - mean_flow_norm_sq).clamp(min=0).unsqueeze(-1)  # (B, K, 1)
            
            # Flow magnitude per slot: ||mean_flow||
            flow_mag = mean_flow.norm(dim=-1, keepdim=True)  # (B, K, 1)
            
            # Frame diff energy per slot
            energy_float = energy.to(attn_norm.dtype)
            slot_energy = torch.bmm(attn_norm, energy_float.unsqueeze(-1))  # (B, K, 1)
            
            # Concatenate: 5d
            frame_flow_stats = torch.cat([
                mean_flow_x,    # 1d
                mean_flow_y,    # 1d
                flow_var,       # 1d
                flow_mag,       # 1d
                slot_energy,    # 1d
            ], dim=-1)  # (B, K, 5)

            if cut_mask is not None and (t - 1) < cut_mask.shape[1]:
                frame_flow_stats = frame_flow_stats.masked_fill(
                    cut_mask[:, t - 1].view(B, 1, 1),
                    0.0,
                )
            
            flow_stats_list.append(frame_flow_stats)
        
        # Stack along time: (B, T, K, 5)
        flow_stats = torch.stack(flow_stats_list, dim=1)
        
        return flow_stats


class XTYTProfileStats(nn.Module):
    """
    Extract XT/YT profile statistics from marginalized attention maps.
    
    For each slot, project the 2D attention map onto X and Y axes to get
    1D "attention profiles", then compute higher-order statistics from
    these profiles that are NOT already captured by AttentionStatistics.
    
    AttentionStatistics already provides: cx, cy (1st moments), σ_xx, σ_yy,
    σ_xy (2nd moments), mass, max_attn, entropy, border_touch.
    
    This module adds COMPLEMENTARY higher-order features:
        - 3rd moments (skewness): asymmetry of attention distribution per axis
        - 4th moments (kurtosis): peakedness / tail heaviness per axis
        - Aspect ratio: σ_x / σ_y (explicit elongation)
        - Per-axis peak sharpness: max(profile) * axis_size (unimodal vs spread)
        - Per-axis entropy: how spread the marginal is (finer than global entropy)
    
    Output per slot per frame: 8d
        [x_skew, x_kurt, y_skew, y_kurt, aspect_ratio, x_peak, y_peak, ent_ratio]
    
    Note: This module has NO learnable parameters.
    
    Args:
        spatial_size: H = W of the patch grid (e.g., 27 for 384/14)
    """
    
    def __init__(self, spatial_size: int = 27):
        super().__init__()
        self.spatial_size = spatial_size
        self.output_dim = 8
        
        # Coordinate grids normalized to [0, 1]
        xs = torch.linspace(0, 1, spatial_size)
        ys = torch.linspace(0, 1, spatial_size)
        self.register_buffer('xs', xs)  # (W,)
        self.register_buffer('ys', ys)  # (H,)
    
    def forward(self, attention: torch.Tensor) -> torch.Tensor:
        """
        Compute XT/YT profile statistics from attention maps.
        
        Args:
            attention: (B, T, K, N) attention maps (already detached from SA).
                       N = H * W = spatial_size^2
            
        Returns:
            profile_stats: (B, T, K, 8) per-slot XT/YT profile features
        """
        B, T, K, N = attention.shape
        H = W = self.spatial_size
        
        # Reshape to spatial: (B, T, K, H, W)
        A_map = attention.view(B, T, K, H, W)
        
        # ---- Marginalized attention profiles ----
        # X-profile: project out Y → (B, T, K, W)
        margin_x = A_map.sum(dim=3)
        # Y-profile: project out X → (B, T, K, H)
        margin_y = A_map.sum(dim=4)
        
        # Normalize to valid probability distributions
        margin_x = margin_x / margin_x.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        margin_y = margin_y / margin_y.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        
        # ---- X-profile statistics ----
        xs = self.xs  # (W,)
        
        # Mean (1st moment)
        x_mean = (margin_x * xs).sum(dim=-1, keepdim=True)  # (B, T, K, 1)
        
        # Std (2nd moment)
        x_var = (margin_x * (xs - x_mean) ** 2).sum(dim=-1, keepdim=True)  # (B, T, K, 1)
        x_std = x_var.sqrt().clamp(min=1e-6)
        
        # Standardized deviations for higher moments
        x_z = (xs - x_mean) / x_std  # (B, T, K, W)
        
        # Skewness (3rd moment): asymmetry
        x_skew = (margin_x * x_z ** 3).sum(dim=-1, keepdim=True)  # (B, T, K, 1)
        
        # Kurtosis (4th moment): peakedness. Subtract 3 for excess kurtosis
        # (normal distribution has kurtosis=3, so excess=0)
        x_kurt = (margin_x * x_z ** 4).sum(dim=-1, keepdim=True) - 3.0  # (B, T, K, 1)
        
        # ---- Y-profile statistics ----
        ys = self.ys  # (H,)
        
        y_mean = (margin_y * ys).sum(dim=-1, keepdim=True)
        y_var = (margin_y * (ys - y_mean) ** 2).sum(dim=-1, keepdim=True)
        y_std = y_var.sqrt().clamp(min=1e-6)
        y_z = (ys - y_mean) / y_std
        
        y_skew = (margin_y * y_z ** 3).sum(dim=-1, keepdim=True)
        y_kurt = (margin_y * y_z ** 4).sum(dim=-1, keepdim=True) - 3.0
        
        # ---- Cross-axis & shape features ----
        
        # Aspect ratio: x_std / y_std (>1 = horizontally elongated)
        aspect_ratio = x_std / y_std  # (B, T, K, 1)
        
        # Peak sharpness per axis: log(max(profile) * axis_length)
        # Uniform distribution gives log(1.0)=0; peaked gives positive
        # Using log scale to prevent dominating MSE loss (raw peak~2-22)
        x_peak = (margin_x.max(dim=-1, keepdim=True).values * W).clamp(min=1e-6).log()  # (B, T, K, 1)
        y_peak = (margin_y.max(dim=-1, keepdim=True).values * H).clamp(min=1e-6).log()  # (B, T, K, 1)
        
        # Entropy ratio: ent_x / ent_y
        # Captures directional spread asymmetry in a scale-invariant way
        ent_x = -(margin_x * (margin_x + 1e-10).log()).sum(dim=-1, keepdim=True)
        ent_y = -(margin_y * (margin_y + 1e-10).log()).sum(dim=-1, keepdim=True)
        log_axis = torch.tensor(float(W), device=attention.device).log()
        ent_x_norm = ent_x / log_axis  # normalized to [0, 1]
        ent_y_norm = ent_y / log_axis
        # Ratio: values near 1 = isotropic, far from 1 = anisotropic
        ent_ratio = ent_x_norm / ent_y_norm.clamp(min=1e-6)  # (B, T, K, 1)
        
        # ---- Concatenate: 8d ----
        profile_stats = torch.cat([
            x_skew,        # 1d: X-profile asymmetry (3rd moment)
            x_kurt,        # 1d: X-profile peakedness (4th moment, excess)
            y_skew,        # 1d: Y-profile asymmetry
            y_kurt,        # 1d: Y-profile peakedness
            aspect_ratio,  # 1d: σ_x / σ_y elongation
            x_peak,        # 1d: X-profile max sharpness
            y_peak,        # 1d: Y-profile max sharpness
            ent_ratio,     # 1d: entropy_x / entropy_y (isotropy)
        ], dim=-1)  # (B, T, K, 8)
        
        return profile_stats


class TrajectoryEncoder(nn.Module):
    """
    Encode per-slot per-frame spatial descriptors into trajectory features
    using 1D causal convolution stack.
    
    Input: spatial descriptor g_{t,k} ∈ R^{D_in} per slot per frame
    Processing:
        1. Append 1st and 2nd order temporal differences → 3 * D_in
        2. 1D causal conv stack → D_out
    Output: trajectory feature traj_{t,k} ∈ R^{D_out}
    
    Args:
        input_dim: dimension of raw spatial descriptor
            Step 1: 12 (attn-stats only)
            Step 2: 17 (attn-stats 12d + flow 5d)
        hidden_dim: conv hidden dimension
        output_dim: trajectory feature dimension (D_t)
        kernel_size: conv kernel size
        num_layers: number of conv layers
    """
    
    def __init__(
        self,
        input_dim: int = 12,
        hidden_dim: int = 128,
        output_dim: int = 64,
        kernel_size: int = 5,
        num_layers: int = 3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # After appending 1st + 2nd order diffs: 3 * input_dim
        diff_dim = 3 * input_dim
        
        # Build causal conv stack
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.acts = nn.ModuleList()
        
        in_ch = diff_dim
        for i in range(num_layers):
            out_ch = hidden_dim if i < num_layers - 1 else output_dim
            ks = kernel_size if i < num_layers - 1 else 3  # smaller kernel for last layer
            self.convs.append(CausalConv1D(in_ch, out_ch, ks))
            self.norms.append(nn.LayerNorm(out_ch))
            if i < num_layers - 1:
                self.acts.append(nn.GELU())
            else:
                self.acts.append(nn.Identity())
            in_ch = out_ch
    
    def _append_temporal_diffs(self, g: torch.Tensor) -> torch.Tensor:
        """
        Append 1st and 2nd order temporal differences.
        
        Args:
            g: (B, T, K, D) raw spatial descriptors
        Returns:
            g_plus: (B, T, K, 3*D) with [g_t, g_t - g_{t-1}, g_t - g_{t-2}]
        """
        B, T, K, D = g.shape
        
        # 1st order diff: g_t - g_{t-1}, zero-padded at t=0
        diff1 = torch.zeros_like(g)
        diff1[:, 1:] = g[:, 1:] - g[:, :-1]
        
        # 2nd order diff: g_t - g_{t-2}, zero-padded at t=0,1
        diff2 = torch.zeros_like(g)
        diff2[:, 2:] = g[:, 2:] - g[:, :-2]
        
        return torch.cat([g, diff1, diff2], dim=-1)  # (B, T, K, 3*D)
    
    def _forward_contiguous(self, spatial_descriptors: torch.Tensor) -> torch.Tensor:
        """Encode a sequence known to contain no scene boundary."""
        B, T, K, D = spatial_descriptors.shape

        g_plus = self._append_temporal_diffs(spatial_descriptors)
        x = g_plus.permute(0, 2, 3, 1).reshape(B * K, -1, T)

        for conv, norm, act in zip(self.convs, self.norms, self.acts):
            x = conv(x)
            x = x.permute(0, 2, 1)
            x = norm(x)
            x = act(x)
            x = x.permute(0, 2, 1)

        x = x.permute(0, 2, 1)
        x = x.reshape(B, K, T, -1)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        spatial_descriptors: torch.Tensor,
        scene_cut_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            spatial_descriptors: (B, T, K, D_in) raw per-slot spatial descriptors
                Step 1: D_in=12 (attention stats only)
                Step 2: D_in=17 (attention stats 12d + flow 5d)
            scene_cut_mask: (B, T-1) bool. Each shot is encoded independently
                so temporal differences and causal-convolution history do not
                leak across a hard cut.
                
        Returns:
            trajectory: (B, T, K, D_out) trajectory features
        """
        B, T, K, D = spatial_descriptors.shape

        if scene_cut_mask is None or scene_cut_mask.numel() == 0:
            return self._forward_contiguous(spatial_descriptors)

        cuts = scene_cut_mask.to(
            device=spatial_descriptors.device, dtype=torch.bool,
        )
        if cuts.dim() == 1:
            cuts = cuts.unsqueeze(0).expand(B, -1)
        cuts = cuts[:, : max(T - 1, 0)]
        if not bool(cuts.any()):
            return self._forward_contiguous(spatial_descriptors)

        batch_outputs = []
        for b in range(B):
            boundaries = [0]
            boundaries.extend(
                (torch.where(cuts[b])[0] + 1).detach().cpu().tolist()
            )
            boundaries.append(T)
            shot_outputs = [
                self._forward_contiguous(
                    spatial_descriptors[b:b + 1, start:end],
                )
                for start, end in zip(boundaries[:-1], boundaries[1:])
                if end > start
            ]
            batch_outputs.append(torch.cat(shot_outputs, dim=1))
        return torch.cat(batch_outputs, dim=0)


class TrajPredHead(nn.Module):
    """
    Predict future spatial descriptors from current trajectory feature.
    
    For L_traj_pred: predict g_{t+Δ} from traj_t.
    Target: sg(g_{t+Δ,k}) — the raw spatial descriptor at future frame.
    
    Args:
        traj_dim: input trajectory feature dimension
        target_dim: spatial descriptor dimension to predict
        hidden_dim: MLP hidden dimension
        deltas: list of temporal offsets to predict
    """
    
    def __init__(
        self,
        traj_dim: int = 64,
        target_dim: int = 12,
        hidden_dim: int = 64,
        deltas: tuple = (1, 3),
    ):
        super().__init__()
        self.deltas = deltas
        self.target_dim = target_dim
        
        # One MLP per delta (different deltas may need different prediction patterns)
        self.heads = nn.ModuleDict()
        for d in deltas:
            self.heads[str(d)] = nn.Sequential(
                nn.LayerNorm(traj_dim),
                nn.Linear(traj_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, target_dim),
            )
    
    def forward(
        self,
        trajectory: torch.Tensor,
        spatial_descriptors: torch.Tensor,
        reliability_weights: Optional[torch.Tensor] = None,
        scene_cut_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute L_traj_pred loss with optional reliability weighting.
        
        Args:
            trajectory: (B, T, K, D_traj) trajectory features
            spatial_descriptors: (B, T, K, D_target) raw spatial descriptors (for target)
            reliability_weights: (B, T, K) optional per-slot per-frame weight.
                Typically mass × (1 - entropy): foreground objects get higher weight,
                background/empty slots get lower weight.
                If None, all slots weighted equally (backward compatible).
            scene_cut_mask: (B, T-1) bool. True at index i means frame i → i+1 is a
                hard cut. For prediction delta d, a source frame t is masked out
                whenever ANY cut falls inside the window [t, t+d): predicting the
                post-cut frame's descriptor from a pre-cut trajectory state is a
                cross-shot target (pure noise) and must not supervise the heads.
                If None, no cut masking (backward compatible).
            
        Returns:
            Dict with:
                - 'loss': total trajectory prediction loss
                - 'loss_per_delta': dict of per-delta losses
        """
        B, T, K, _ = trajectory.shape
        device = trajectory.device

        # Pre-normalize the cut mask shape once. We need, per delta d and per
        # source frame t∈[0,T-d), whether the window of transitions
        # scene_cut_mask[:, t:t+d] contains any cut.
        sc = None
        if scene_cut_mask is not None and scene_cut_mask.numel() > 0:
            sc = scene_cut_mask.to(device=device, dtype=torch.bool)
            if sc.dim() == 1:
                sc = sc.unsqueeze(0).expand(B, -1)
            sc = sc[:, : max(T - 1, 0)]
        
        total_loss = torch.tensor(0.0, device=device)
        loss_per_delta = {}
        n_valid_deltas = 0
        
        for d in self.deltas:
            d_str = str(d)
            if T <= d:
                continue
            
            # Source: trajectory at frames 0..T-1-d
            src = trajectory[:, :T-d]             # (B, T-d, K, D_traj)
            
            # Target: spatial descriptor at frames d..T-1 (stop gradient)
            tgt = spatial_descriptors[:, d:].detach()  # (B, T-d, K, D_target)
            
            # Predict
            pred = self.heads[d_str](src)         # (B, T-d, K, D_target)
            
            # Per-element MSE
            mse = (pred - tgt) ** 2  # (B, T-d, K, D_target)

            # Effective per-(b, t, k) weight. Start from reliability (or ones),
            # then zero out source frames whose [t, t+d) window crosses a cut.
            if reliability_weights is not None:
                # Use source frames' weights (frames 0..T-1-d)
                w = reliability_weights[:, :T-d].detach().clone()  # (B, T-d, K)
            else:
                w = torch.ones(B, T - d, K, device=device, dtype=mse.dtype)

            if sc is not None and sc.shape[1] >= d:
                # window_has_cut[b, t] = any(sc[b, t:t+d]) for t in [0, T-d)
                # unfold over the transition axis: (B, num_windows, d)
                windows = sc.float().unfold(1, d, 1)        # (B, (T-1)-d+1, d)
                window_has_cut = windows.sum(dim=-1) > 0     # (B, T-d)  [(T-1)-d+1 == T-d]
                valid = (~window_has_cut).to(dtype=w.dtype)  # (B, T-d)
                w = w * valid.unsqueeze(-1)                  # broadcast over K
            elif sc is not None and 0 < sc.shape[1] < d:
                # Sequence shorter than the delta window: every source frame's
                # window necessarily includes the whole (short) clip; if it has
                # any cut at all, mask everything for this delta.
                if bool(sc.any()):
                    w = torch.zeros_like(w)

            # Normalize weights to mean=1 to preserve loss scale (guard the
            # all-masked case where the mean is 0).
            w_mean = w.mean().clamp(min=1e-8)
            w = w / w_mean
            weighted_mse = mse * w.unsqueeze(-1)  # (B, T-d, K, D_target)
            delta_loss = weighted_mse.mean()
            
            loss_per_delta[f'delta_{d}'] = delta_loss.detach()
            
            total_loss = total_loss + delta_loss
            n_valid_deltas += 1
        
        if n_valid_deltas > 0:
            total_loss = total_loss / n_valid_deltas
        
        return {
            'loss': total_loss,
            'loss_per_delta': loss_per_delta,
        }
