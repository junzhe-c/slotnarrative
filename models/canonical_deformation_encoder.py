"""
⚠️ DEPRECATED: Use models/unified_slot_encoder.py instead.

This file is kept for backward compatibility. The UnifiedSlotEncoder in
unified_slot_encoder.py merges all functionality from both this file and
the old unified_slot_encoder.py.

Migration guide:
    - build_canonical_deformation_encoder() → build_unified_slot_encoder()
    - forward(phase=0) → forward(enable_deformation=False)
    - forward(phase=1) → forward(enable_deformation=True)
    - HungarianAligner → SinkhornAligner (automatic in unified)

Canonical Deformation Slot Video Encoder.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Any, Literal
from contextlib import nullcontext
import math

from .vision_encoder.frozen_encoder import build_vision_encoder
from .slot_modules.slot_attention import SlotAttention
from .slot_modules.hungarian_alignment import HungarianAligner
from .slot_modules.xtyt_motion import XTYTMotionEncoder
from .slot_modules.deformation import DeformationModule
from .slot_modules.empty_slot_gate import EmptySlotGate
from .decoder.feature_decoder import build_decoder


class FeatureAdapter(nn.Module):
    """Feature adapter MLP g_ψ that transforms frozen encoder features."""
    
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
    """Learnable positional encoding for patch features."""
    
    def __init__(self, num_positions: int, dim: int):
        super().__init__()
        self.encoding = nn.Parameter(torch.randn(1, num_positions, dim) * 0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N = x.shape[1]
        if N <= self.encoding.shape[1]:
            return x + self.encoding[:, :N, :]
        else:
            import torch.nn.functional as F
            pos_enc = F.interpolate(
                self.encoding.permute(0, 2, 1), size=N, mode='linear', align_corners=False
            ).permute(0, 2, 1)
            return x + pos_enc


class CanonicalDeformationSlotEncoder(nn.Module):
    """
    Slot Video Encoder with Canonical + Deformation framework.
    
    Key differences from SlotContrast:
    1. No contrastive loss - uses explicit Hungarian alignment
    2. Canonical representation from first frame
    3. XT/YT motion features for deformation conditioning
    4. Deformation module predicts per-frame slots
    5. Temporal propagation for slot tracking
    
    Args:
        vision_encoder_*: Vision encoder configuration
        num_slots: Number of object slots K
        slot_dim: Dimension of slot representations
        slot_iterations: Number of slot attention iterations
        deform_type: 'mlp' or 'film' for deformation module
        empty_slot_threshold: Threshold for empty slot detection
        use_feature_adapter: Whether to use feature adapter
        use_temporal_propagation: Whether to propagate slots across frames
        propagation_confidence_threshold: Reset slots below this confidence
        canonical_anchor_interval: Blend with canonical every M frames (0=disabled)
    """
    
    def __init__(
        self,
        # Vision encoder
        vision_encoder_name: str = "siglip",
        vision_encoder_model: str = "google/siglip-so400m-patch14-384",
        vision_encoder_freeze: bool = True,
        vision_encoder_kwargs: Optional[Dict[str, Any]] = None,
        # Feature adapter
        use_feature_adapter: bool = True,
        adapter_hidden_dim: Optional[int] = None,
        adapter_num_layers: int = 2,
        # Slot attention
        num_slots: int = 11,
        slot_dim: int = 256,
        slot_hidden_dim: int = 512,
        slot_iterations: int = 3,
        slot_learned_init: bool = True,
        # Temporal propagation (NEW)
        use_temporal_propagation: bool = True,  # Enable warm-start
        propagation_confidence_threshold: float = 0.05,  # Reset low-conf slots
        canonical_anchor_interval: int = 0,  # 0 = disabled, e.g., 4 = every 4 frames
        # Deformation
        deform_type: Literal['mlp', 'film'] = 'mlp',
        deform_hidden_dim: Optional[int] = None,
        deform_num_layers: int = 2,
        # Empty slot gate
        empty_slot_threshold: float = 0.1,
        # Decoder
        use_decoder: bool = True,
        decoder_type: str = "mlp",
    ):
        super().__init__()
        
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.slot_iterations = slot_iterations
        
        # Temporal propagation settings
        self.use_temporal_propagation = use_temporal_propagation
        self.propagation_confidence_threshold = propagation_confidence_threshold
        self.canonical_anchor_interval = canonical_anchor_interval
        
        # ============================================
        # 1. Frozen vision encoder
        # ============================================
        self.vision_encoder = build_vision_encoder(
            name=vision_encoder_name,
            model_name=vision_encoder_model,
            **(vision_encoder_kwargs or {}),
        )
        self.vision_encoder_frozen = vision_encoder_freeze
        if self.vision_encoder_frozen:
            for param in self.vision_encoder.parameters():
                param.requires_grad = False
            self.vision_encoder.eval()
        
        self.vision_dim = self.vision_encoder.get_output_dim()
        self.num_patches = self.vision_encoder.get_num_patches()
        self.spatial_size = int(math.sqrt(self.num_patches))
        
        # ============================================
        # 2. Feature adapter
        # ============================================
        self.use_feature_adapter = use_feature_adapter
        if use_feature_adapter:
            self.feature_adapter = FeatureAdapter(
                input_dim=self.vision_dim,
                output_dim=slot_dim,
                hidden_dim=adapter_hidden_dim,
                num_layers=adapter_num_layers,
            )
            sa_input_dim = slot_dim
        else:
            self.feature_adapter = None
            sa_input_dim = self.vision_dim
        
        self.pos_encoding = PositionalEncoding(self.num_patches, sa_input_dim)
        
        # ============================================
        # 3. Slot Attention (per-frame)
        # ============================================
        self.slot_attention = SlotAttention(
            num_slots=num_slots,
            input_dim=sa_input_dim,
            slot_dim=slot_dim,
            hidden_dim=slot_hidden_dim,
            num_iterations=slot_iterations,
            learned_init=slot_learned_init,
        )
        
        # ============================================
        # 4. Hungarian Alignment
        # ============================================
        self.aligner = HungarianAligner(normalize=True)
        
        # ============================================
        # 5. XT/YT Motion Feature Extraction
        # ============================================
        # Motion features use vision_dim (not slot_dim) since we extract from Z
        self.motion_encoder = XTYTMotionEncoder(
            feature_dim=self.vision_dim,
            output_dim=None,  # Keep 2 * vision_dim
            use_projection=False,
        )
        
        # ============================================
        # 6. Deformation Module
        # ============================================
        motion_dim = 2 * self.vision_dim  # XT + YT concatenated
        self.deformation = DeformationModule(
            canonical_dim=slot_dim,
            motion_dim=motion_dim,
            deform_type=deform_type,
            hidden_dim=deform_hidden_dim,
            num_layers=deform_num_layers,
        )
        
        # ============================================
        # 7. Empty Slot Gate
        # ============================================
        self.empty_slot_gate = EmptySlotGate(
            threshold=empty_slot_threshold,
            learnable=False,
            soft_gate=False,
        )
        
        # ============================================
        # 8. Decoder (for reconstruction loss)
        # ============================================
        self.use_decoder = use_decoder
        if use_decoder:
            self.decoder = build_decoder(
                name=decoder_type,
                slot_dim=slot_dim,
                output_dim=self.vision_dim,
                num_patches=self.num_patches,
                hidden_dims=[1024, 1024, 1024],
            )
        else:
            self.decoder = None
    
    def extract_vision_features(self, frames: torch.Tensor) -> torch.Tensor:
        """Extract frozen vision features."""
        B, T, C, H, W = frames.shape
        frames_flat = frames.reshape(B * T, C, H, W)
        
        grad_context = torch.no_grad() if self.vision_encoder_frozen else nullcontext()
        with grad_context:
            features = self.vision_encoder(frames_flat)  # (B*T, N, D_v)
        
        N, D_v = features.shape[1], features.shape[2]
        return features.reshape(B, T, N, D_v)
    
    def adapt_features(self, vision_features: torch.Tensor) -> torch.Tensor:
        """Apply feature adapter and positional encoding."""
        B, T, N, D = vision_features.shape
        
        if self.use_feature_adapter:
            adapted = self.feature_adapter(
                vision_features.reshape(B * T, N, D)
            ).reshape(B, T, N, self.slot_dim)
        else:
            adapted = vision_features
        
        # Add positional encoding
        adapted_flat = adapted.reshape(B * T, N, -1)
        adapted_flat = self.pos_encoding(adapted_flat)
        return adapted_flat.reshape(B, T, N, -1)
    
    def slot_attention_per_frame(
        self, 
        features: torch.Tensor,
        use_temporal_propagation: bool = True,
        confidence_threshold: float = 0.05,
        canonical_anchor_interval: int = 0,  # 0 = disabled
    ) -> tuple:
        """
        Apply slot attention with temporal propagation.
        
        Args:
            features: (B, T, N, D) adapted features
            use_temporal_propagation: If True, use previous frame's slots as init
            confidence_threshold: Slots with attention mass below this reset to learned init
            canonical_anchor_interval: Every M frames, blend with canonical (0 = disabled)
        
        Returns:
            slots: (B, T, K, D_s)
            attention: (B, T, K, N)
        """
        B, T, N, D = features.shape
        
        slots_list = []
        attn_list = []
        
        slots_prev = None
        canonical_slots = None  # Will store t=0 slots for anchoring
        
        for t in range(T):
            h_t = features[:, t]  # (B, N, D)
            
            # Determine initial slots for this frame
            if t == 0 or not use_temporal_propagation:
                # First frame or no propagation: use learned init
                init_slots = None
            else:
                # Warm-start: use previous frame's slots (with stopgrad)
                init_slots = slots_prev.detach()  # stopgrad to prevent gradient explosion
                
                # === Anti-drift mechanism 1: Confidence-based reset ===
                # Reset low-confidence slots to learned init
                if confidence_threshold > 0 and attn_prev is not None:
                    # Compute attention mass per slot (sum over spatial dim, normalized)
                    slot_mass = attn_prev.sum(dim=-1) / N  # (B, K), in [0, ~1/K*N/N] = [0, 1]
                    low_conf_mask = slot_mass < confidence_threshold  # (B, K)
                    
                    if low_conf_mask.any():
                        # Get learned init slots (slot_mu is the learned initialization)
                        learned_init = self.slot_attention.slot_mu.expand(B, -1, -1)  # (B, K, D)
                        # Replace low-confidence slots with learned init
                        init_slots = torch.where(
                            low_conf_mask.unsqueeze(-1),  # (B, K, 1)
                            learned_init,
                            init_slots
                        )
                
                # === Anti-drift mechanism 2: Canonical anchoring ===
                # Every M frames, blend with canonical (t=0) to prevent drift
                if canonical_anchor_interval > 0 and t % canonical_anchor_interval == 0 and canonical_slots is not None:
                    # Soft blend: 80% current, 20% canonical
                    anchor_weight = 0.2
                    init_slots = (1 - anchor_weight) * init_slots + anchor_weight * canonical_slots.detach()
            
            # Run Slot Attention
            slots_t, attn_t = self.slot_attention(
                h_t,
                slots=init_slots,
                num_iterations=self.slot_iterations,
                return_attention=True,
            )
            
            slots_list.append(slots_t)
            attn_list.append(attn_t)
            
            # Store for next frame
            slots_prev = slots_t
            attn_prev = attn_t
            
            # Store canonical (t=0) for anchoring
            if t == 0:
                canonical_slots = slots_t
        
        slots = torch.stack(slots_list, dim=1)  # (B, T, K, D_s)
        attention = torch.stack(attn_list, dim=1)  # (B, T, K, N)
        
        return slots, attention
    
    def slot_attention_per_frame_independent(
        self, 
        features: torch.Tensor,
    ) -> tuple:
        """
        Apply slot attention independently to each frame (no propagation).
        Used for ablation or when temporal propagation is not desired.
        """
        B, T, N, D = features.shape
        
        slots_list = []
        attn_list = []
        
        for t in range(T):
            h_t = features[:, t]  # (B, N, D)
            slots_t, attn_t = self.slot_attention(
                h_t,
                slots=None,  # Use learned init each frame
                num_iterations=self.slot_iterations,
                return_attention=True,
            )
            slots_list.append(slots_t)
            attn_list.append(attn_t)
        
        slots = torch.stack(slots_list, dim=1)  # (B, T, K, D_s)
        attention = torch.stack(attn_list, dim=1)  # (B, T, K, N)
        
        return slots, attention
    
    def forward(
        self,
        frames: torch.Tensor,
        return_intermediates: bool = False,
        phase: int = 1,  # 0: Phase-0 (no deformation), 1: Phase-1 (full pipeline)
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            frames: (B, T, C, H, W) video frames
            return_intermediates: Whether to return intermediate representations
            phase: Training phase
                   - 0: Phase-0 (SlotAttention + Decoder only, no deformation)
                   - 1: Phase-1 (full pipeline with deformation)
            
        Returns:
            Dictionary with:
                - 's_hat': (B, T, K, D) deformed slot predictions (Phase-1) or slots_aligned (Phase-0)
                - 'slots_aligned': (B, T, K, D) aligned slots (target for L_pred)
                - 'delta': (B, T, K, D) deformation residuals (for L_smooth), zeros in Phase-0
                - 'canonical': (B, K, D) canonical slots
                - 'slot_mask': (B, T, K) valid slot mask
                - 'reconstruction': (B, T, N, D_v) decoded features
                - 'reconstruction_target': (B, T, N, D_v) original vision features
                - 'attention_aligned': (B, T, K, N) aligned attention maps
        """
        B, T, C, H, W = frames.shape
        
        # ========== Step 1: Extract vision features ==========
        vision_features = self.extract_vision_features(frames)  # (B, T, N, D_v)
        
        # ========== Step 2: Adapt features ==========
        adapted_features = self.adapt_features(vision_features)  # (B, T, N, D_s)
        
        # ========== Step 3: Per-frame Slot Attention ==========
        slots, attention = self.slot_attention_per_frame(
            adapted_features,
            use_temporal_propagation=self.use_temporal_propagation,
            confidence_threshold=self.propagation_confidence_threshold,
            canonical_anchor_interval=self.canonical_anchor_interval,
        )
        # slots: (B, T, K, D_s), attention: (B, T, K, N)
        
        # ========== Step 4: Hungarian Alignment ==========
        slots_aligned, attention_aligned = self.aligner(slots, attention)
        # slots_aligned: (B, T, K, D_s), attention_aligned: (B, T, K, N)
        
        # ========== Step 5: Extract Canonical (first frame) ==========
        canonical = slots_aligned[:, 0]  # (B, K, D_s)
        
        # ========== Step 6 & 7: Motion Features & Deformation ==========
        # Phase-0: Skip deformation, use slots_aligned directly
        # Phase-1: Full deformation pipeline
        if phase == 0:
            # Phase-0: No deformation
            # s_hat = slots_aligned (identity mapping)
            # delta = zeros (no deformation)
            s_hat = slots_aligned
            delta = torch.zeros_like(slots_aligned)
            motion_features = None
        else:
            # Phase-1: Full deformation pipeline
            motion_features = self.motion_encoder(vision_features, attention_aligned)
            # motion_features: (B, T, K, 2*D_v)
            s_hat, delta = self.deformation(canonical, motion_features)
            # s_hat: (B, T, K, D_s), delta: (B, T, K, D_s)
        
        # ========== Step 8: Empty Slot Gate ==========
        slot_mask, coverage = self.empty_slot_gate(
            attention_aligned, return_coverage=True
        )  # slot_mask: (B, T, K)
        
        # ========== Step 9: Reconstruction ==========
        outputs = {
            's_hat': s_hat,
            'slots_aligned': slots_aligned,
            'delta': delta,
            'canonical': canonical,
            'slot_mask': slot_mask,
            'attention_aligned': attention_aligned,
            'vision_features': vision_features,
            # ALWAYS include raw slots for diagnostics
            'slots': slots,  # RAW slots before alignment
            'attention': attention,  # RAW attention before alignment
        }
        
        if self.use_decoder and self.decoder is not None:
            # ========== 关键修改 ==========
            # Phase-0 和 Phase-1 都使用 slots_aligned 做重建！
            # 
            # 原因：
            # 1. L_rec 是锚点，必须保持 Slot Attention 的分割能力
            # 2. 如果用 s_hat 重建，Slot Attention 失去约束会退化
            # 3. Deformation 通过 L_consist 和 L_deform 单独训练
            # 
            # s_hat 只用于：
            # - L_consist: 让 SA 向 s_hat 学习时序一致性
            # - L_deform: 让 Deformation 学习预测
            reconstruction = self.decoder(slots_aligned, num_patches=self.num_patches)
            outputs['reconstruction'] = reconstruction
            outputs['reconstruction_target'] = vision_features
        
        if return_intermediates:
            outputs['slots_raw'] = slots
            outputs['attention_raw'] = attention
            outputs['adapted_features'] = adapted_features
            outputs['motion_features'] = motion_features
            outputs['slot_coverage'] = coverage
        
        return outputs
    
    def get_raw_slots_and_attention(self, frames: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Get RAW slots and attention BEFORE Hungarian alignment.
        
        Used for Phase-0 diagnostics to evaluate matching quality.
        """
        B, T, C, H, W = frames.shape
        
        # Extract and adapt features
        vision_features = self.extract_vision_features(frames)
        adapted_features = self.adapt_features(vision_features)
        
        # Per-frame Slot Attention with temporal propagation (NO alignment)
        slots, attention = self.slot_attention_per_frame(
            adapted_features,
            use_temporal_propagation=self.use_temporal_propagation,
            confidence_threshold=self.propagation_confidence_threshold,
            canonical_anchor_interval=self.canonical_anchor_interval,
        )
        
        return {
            'slots': slots,
            'attention': attention,
        }
    
    def get_canonical_slots(self, frames: torch.Tensor) -> torch.Tensor:
        """Extract canonical slots for downstream use."""
        with torch.no_grad():
            outputs = self.forward(frames)
        return outputs['canonical']
    
    def get_deformed_slots(self, frames: torch.Tensor) -> torch.Tensor:
        """Get deformed slot predictions for all frames."""
        with torch.no_grad():
            outputs = self.forward(frames)
        return outputs['s_hat']


def build_canonical_deformation_encoder(config: Dict[str, Any]) -> CanonicalDeformationSlotEncoder:
    """Build CanonicalDeformationSlotEncoder from config."""
    model_cfg = config.get('model', config)
    
    # Vision encoder
    vision_cfg = model_cfg.get('vision_encoder', {})
    
    # Feature adapter
    adapter_cfg = model_cfg.get('feature_adapter', {})
    
    # Slot attention
    slot_cfg = model_cfg.get('slot_attention', {})
    
    # Temporal propagation (NEW)
    temporal_cfg = model_cfg.get('temporal_propagation', {})
    
    # Deformation
    deform_cfg = model_cfg.get('deformation', {})
    
    # Decoder
    decoder_cfg = model_cfg.get('decoder', {})
    
    return CanonicalDeformationSlotEncoder(
        # Vision encoder
        vision_encoder_name=vision_cfg.get('name', 'siglip'),
        vision_encoder_model=vision_cfg.get('checkpoint', 'google/siglip-so400m-patch14-384'),
        vision_encoder_freeze=vision_cfg.get('freeze', True),
        vision_encoder_kwargs=vision_cfg.get('kwargs', {}),
        # Feature adapter
        use_feature_adapter=adapter_cfg.get('enable', True),
        adapter_hidden_dim=adapter_cfg.get('hidden_dim', None),
        adapter_num_layers=adapter_cfg.get('num_layers', 2),
        # Slot attention
        num_slots=slot_cfg.get('num_slots', 11),
        slot_dim=slot_cfg.get('slot_dim', 256),
        slot_hidden_dim=slot_cfg.get('hidden_dim', 512),
        slot_iterations=slot_cfg.get('num_iterations', 3),
        slot_learned_init=slot_cfg.get('learned_init', True),
        # Temporal propagation (NEW)
        use_temporal_propagation=temporal_cfg.get('enable', True),
        propagation_confidence_threshold=temporal_cfg.get('confidence_threshold', 0.05),
        canonical_anchor_interval=temporal_cfg.get('anchor_interval', 0),
        # Deformation
        deform_type=deform_cfg.get('type', 'mlp'),
        deform_hidden_dim=deform_cfg.get('hidden_dim', None),
        deform_num_layers=deform_cfg.get('num_layers', 2),
        # Empty slot
        empty_slot_threshold=model_cfg.get('empty_slot_threshold', 0.1),
        # Decoder
        use_decoder=decoder_cfg.get('enable', True),
        decoder_type=decoder_cfg.get('type', 'mlp'),
    )