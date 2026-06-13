"""
Unified Canonical Deformation Slot Video Encoder.

支持两种 canonical 策略：
1. first_frame: canonical = slots_aligned[:, 0] (固定第一帧)
2. previous_frame: canonical = slots_aligned[:, t-1] (滑动窗口)

相比原始 CanonicalDeformationSlotEncoder 的改进：
- 统一的训练流程，无 Phase 分离
- 灵活的 canonical 选择
- 更清晰的代码结构
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Any, Literal
import math

from models.vision_encoder.frozen_encoder import build_vision_encoder
from models.slot_modules.slot_attention import SlotAttention
from models.slot_modules.hungarian_alignment import HungarianAligner
from models.slot_modules.xtyt_motion import XTYTMotionEncoder
from models.slot_modules.deformation import DeformationModule
from models.slot_modules.empty_slot_gate import EmptySlotGate
from models.slot_modules.slot_memory import SlotMemoryBank, reinit_empty_slots
from models.decoder.feature_decoder import build_decoder


class FeatureAdapter(nn.Module):
    """Feature adapter MLP."""
    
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
    """Learnable positional encoding."""
    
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


class UnifiedSlotEncoder(nn.Module):
    """
    Unified Slot Video Encoder with flexible canonical mode.
    
    支持两种 canonical 策略：
    1. first_frame: canonical = slots_aligned[:, 0]
       - 所有帧共享同一个 canonical
       - 适合短视频或物体外观变化小的场景
       
    2. previous_frame: canonical = slots_aligned[:, t-1]  
       - 每帧使用前一帧作为 canonical
       - 适合长视频或物体外观变化大的场景
       - 类似于 autoregressive 的思路
    
    Args:
        canonical_mode: 'first_frame' or 'previous_frame'
        其他参数同 CanonicalDeformationSlotEncoder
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
        num_slots: int = 15,
        slot_dim: int = 128,
        slot_hidden_dim: int = 512,
        slot_iterations: int = 3,
        slot_learned_init: bool = True,
        # Temporal propagation
        use_temporal_propagation: bool = True,
        propagation_confidence_threshold: float = 0.05,
        # Canonical mode
        canonical_mode: Literal['first_frame', 'previous_frame'] = 'first_frame',
        # Deformation
        deform_type: Literal['mlp', 'film'] = 'mlp',
        deform_hidden_dim: Optional[int] = None,
        deform_num_layers: int = 2,
        # Empty slot gate
        empty_slot_threshold: float = 0.1,
        # Decoder
        use_decoder: bool = True,
        decoder_type: str = "mlp",
        # Slot Memory (Stage 2: handles occlusion + new objects)
        use_slot_memory: bool = False,
        memory_len: int = 10,
        uncovered_threshold: float = 0.1,
        # Differentiated SA iterations (SlotContrast pattern)
        slot_iterations_first: int = 3,
        slot_iterations_other: int = 2,
    ):
        super().__init__()
        
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.slot_iterations = slot_iterations
        self.canonical_mode = canonical_mode
        
        # Temporal propagation settings
        self.use_temporal_propagation = use_temporal_propagation
        self.propagation_confidence_threshold = propagation_confidence_threshold
        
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
        # 3. Slot Attention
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
        self.aligner = HungarianAligner(
            normalize=True,
        )
        
        # ============================================
        # 5. Motion Encoder (XT/YT)
        # ============================================
        self.motion_encoder = XTYTMotionEncoder(
            feature_dim=self.vision_dim,
            output_dim=None,  # Keep 2 * vision_dim
            use_projection=False,
        )
        motion_dim = 2 * self.vision_dim  # XT + YT concatenated
        
        # ============================================
        # 6. Deformation Module
        # ============================================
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
        self.empty_slot_threshold = empty_slot_threshold
        
        # ============================================
        # 7b. Slot Memory (Stage 2)
        # ============================================
        self.use_slot_memory = use_slot_memory
        self.memory_len = memory_len
        self.uncovered_threshold = uncovered_threshold
        self.slot_iterations_first = slot_iterations_first
        self.slot_iterations_other = slot_iterations_other
        
        # ============================================
        # 8. Decoder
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
        """Extract features from frozen vision encoder."""
        B, T, C, H, W = frames.shape
        
        with torch.no_grad() if self.vision_encoder_frozen else torch.enable_grad():
            frames_flat = frames.reshape(B * T, C, H, W)
            features = self.vision_encoder(frames_flat)
            features = features.reshape(B, T, -1, self.vision_dim)
        
        return features
    
    def adapt_features(self, vision_features: torch.Tensor) -> torch.Tensor:
        """Adapt vision features through MLP and add positional encoding."""
        B, T, N, D = vision_features.shape
        
        if self.use_feature_adapter and self.feature_adapter is not None:
            features_flat = vision_features.reshape(B * T, N, D)
            adapted = self.feature_adapter(features_flat)
            adapted = self.pos_encoding(adapted)
            return adapted.reshape(B, T, N, -1)
        else:
            features_flat = vision_features.reshape(B * T, N, D)
            adapted = self.pos_encoding(features_flat)
            return adapted.reshape(B, T, N, D)
    
    def slot_attention_per_frame(
        self,
        adapted_features: torch.Tensor,
        use_temporal_propagation: bool = True,
        confidence_threshold: float = 0.05,
    ) -> tuple:
        """
        Apply slot attention per frame with optional temporal propagation,
        slot memory recovery (P3: occlusion re-id), and empty slot reinit (P2: new objects).
        """
        B, T, N, D = adapted_features.shape
        
        # Initialize memory if enabled
        memory = None
        if self.use_slot_memory:
            memory = SlotMemoryBank(
                self.num_slots, self.slot_dim,
                memory_len=self.memory_len,
                mass_threshold=self.empty_slot_threshold,
            )
            memory.reset(B, adapted_features.device, adapted_features.dtype)
        
        slots_list = []
        attn_list = []
        prev_slots = None
        prev_mass = None
        prev_attn = None
        
        for t in range(T):
            features_t = adapted_features[:, t]  # (B, N, D)
            
            if t == 0 or not use_temporal_propagation:
                # First frame: learned init, more iterations (cold start)
                slots_t, attn_t = self.slot_attention(
                    features_t, slots=None,
                    num_iterations=self.slot_iterations_first,
                    return_attention=True,
                )
            else:
                init_slots = prev_slots.clone()
                n_iters = self.slot_iterations_other  # default: warm start (2 iters)
                need_extra_iters = False
                
                if memory is not None and prev_mass is not None:
                    was_empty = (prev_mass < self.empty_slot_threshold)  # (B, K)
                    
                    if was_empty.any():
                        # ---- A1: Slot Memory recovery (P3: occlusion re-id) ----
                        recovered_slots, recovered_mask = memory.try_recover(was_empty)
                        if recovered_mask.any():
                            init_slots[recovered_mask] = recovered_slots[recovered_mask]
                            need_extra_iters = True
                        
                        # ---- A2: Empty Slot Reinit (P2: new objects) ----
                        still_empty = was_empty & ~recovered_mask
                        if still_empty.any():
                            init_slots = reinit_empty_slots(
                                init_slots, still_empty, features_t,
                                prev_attn, self.uncovered_threshold,
                            )
                            need_extra_iters = True
                
                if need_extra_iters:
                    n_iters = self.slot_iterations_first  # recovered/reinit slots need more iters
                
                slots_t, attn_t = self.slot_attention(
                    features_t, slots=init_slots,
                    num_iterations=n_iters,
                    return_attention=True,
                )
            
            mass_t = attn_t.sum(dim=-1)  # (B, K)
            
            # Update memory with current frame's active slots
            if memory is not None:
                memory.update(slots_t, mass_t)
            
            slots_list.append(slots_t)
            attn_list.append(attn_t)
            prev_slots = slots_t
            prev_mass = mass_t
            prev_attn = attn_t
        
        slots = torch.stack(slots_list, dim=1)      # (B, T, K, D)
        attention = torch.stack(attn_list, dim=1)    # (B, T, K, N)
        
        return slots, attention
    
    def get_canonical_and_deform(
        self,
        slots_aligned: torch.Tensor,
        motion_features: torch.Tensor,
    ) -> tuple:
        """
        Get canonical slots and apply deformation based on canonical_mode.
        
        Args:
            slots_aligned: (B, T, K, D) aligned slots
            motion_features: (B, T, K, D_m) motion features
            
        Returns:
            s_hat: (B, T, K, D) deformed predictions
            delta: (B, T, K, D) deformation residuals
            canonical: (B, T, K, D) or (B, K, D) canonical slots used
        """
        B, T, K, D = slots_aligned.shape
        
        if self.canonical_mode == 'first_frame':
            # 所有帧共享第一帧作为 canonical
            canonical = slots_aligned[:, 0]  # (B, K, D)
            s_hat, delta = self.deformation(canonical, motion_features)
            # canonical 扩展为 (B, T, K, D) 用于返回
            canonical_expanded = canonical.unsqueeze(1).expand(B, T, K, D)
            return s_hat, delta, canonical_expanded
            
        elif self.canonical_mode == 'previous_frame':
            # 每帧使用前一帧作为 canonical
            # t=0: 使用自己作为 canonical (identity)
            # t>0: 使用 t-1 作为 canonical
            
            s_hat_list = []
            delta_list = []
            canonical_list = []
            
            for t in range(T):
                if t == 0:
                    # 第一帧：canonical = 自己，delta = 0
                    canonical_t = slots_aligned[:, 0]  # (B, K, D)
                    s_hat_t = slots_aligned[:, 0]
                    delta_t = torch.zeros_like(s_hat_t)
                else:
                    # 后续帧：canonical = 前一帧
                    canonical_t = slots_aligned[:, t-1]  # (B, K, D)
                    motion_t = motion_features[:, t:t+1]  # (B, 1, K, D_m)
                    s_hat_t, delta_t = self.deformation(canonical_t, motion_t)
                    s_hat_t = s_hat_t.squeeze(1)  # (B, K, D)
                    delta_t = delta_t.squeeze(1)  # (B, K, D)
                
                s_hat_list.append(s_hat_t)
                delta_list.append(delta_t)
                canonical_list.append(canonical_t)
            
            s_hat = torch.stack(s_hat_list, dim=1)  # (B, T, K, D)
            delta = torch.stack(delta_list, dim=1)  # (B, T, K, D)
            canonical = torch.stack(canonical_list, dim=1)  # (B, T, K, D)
            
            return s_hat, delta, canonical
        
        else:
            raise ValueError(f"Unknown canonical_mode: {self.canonical_mode}")
    
    def forward(
        self,
        frames: torch.Tensor,
        return_intermediates: bool = False,
        enable_deformation: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            frames: (B, T, C, H, W) video frames
            return_intermediates: Whether to return intermediate representations
            enable_deformation: Whether to apply deformation module
                               Set to False for warmup period
            
        Returns:
            Dictionary with:
                - 's_hat': (B, T, K, D) deformed predictions
                - 'slots_aligned': (B, T, K, D) aligned slots (target)
                - 'delta': (B, T, K, D) deformation residuals
                - 'canonical': (B, T, K, D) canonical slots used
                - 'slot_mask': (B, T, K) valid slot mask
                - 'reconstruction': (B, T, N, D_v) decoded features
                - 'reconstruction_target': (B, T, N, D_v) original features
                - 'attention_aligned': (B, T, K, N) aligned attention maps
        """
        B, T, C, H, W = frames.shape
        
        # ========== Step 1: Extract vision features ==========
        vision_features = self.extract_vision_features(frames)
        
        # ========== Step 2: Adapt features ==========
        adapted_features = self.adapt_features(vision_features)
        
        # ========== Step 3: Per-frame Slot Attention ==========
        slots, attention = self.slot_attention_per_frame(
            adapted_features,
            use_temporal_propagation=self.use_temporal_propagation,
            confidence_threshold=self.propagation_confidence_threshold,
        )
        
        # ========== Step 4: Hungarian Alignment ==========
        slots_aligned, attention_aligned = self.aligner(slots, attention)
        
        # ========== Step 5: Motion Features ==========
        motion_features = self.motion_encoder(vision_features, attention_aligned)
        
        # ========== Step 6: Canonical + Deformation ==========
        if enable_deformation:
            s_hat, delta, canonical = self.get_canonical_and_deform(
                slots_aligned, motion_features
            )
        else:
            # Warmup: s_hat = slots_aligned, delta = 0
            s_hat = slots_aligned
            delta = torch.zeros_like(slots_aligned)
            canonical = slots_aligned
        
        # ========== Step 7: Empty Slot Gate ==========
        slot_mask, coverage = self.empty_slot_gate(
            attention_aligned, return_coverage=True
        )
        
        # ========== Step 8: Build outputs ==========
        outputs = {
            's_hat': s_hat,
            'slots_aligned': slots_aligned,
            'delta': delta,
            'canonical': canonical,
            'slot_mask': slot_mask,
            'attention_aligned': attention_aligned,
            'vision_features': vision_features,
            'slots': slots,
            'attention': attention,
        }
        
        # ========== Step 9: Reconstruction ==========
        if self.use_decoder and self.decoder is not None:
            reconstruction = self.decoder(slots_aligned, num_patches=self.num_patches)
            outputs['reconstruction'] = reconstruction
            outputs['reconstruction_target'] = vision_features
        
        if return_intermediates:
            outputs['adapted_features'] = adapted_features
            outputs['motion_features'] = motion_features
            outputs['slot_coverage'] = coverage
        
        return outputs


def build_unified_slot_encoder(config: Dict[str, Any]) -> UnifiedSlotEncoder:
    """Build UnifiedSlotEncoder from config."""
    model_cfg = config.get('model', config)
    
    # Vision encoder
    vision_cfg = model_cfg.get('vision_encoder', {})
    
    # Feature adapter
    adapter_cfg = model_cfg.get('feature_adapter', {})
    
    # Slot attention
    slot_cfg = model_cfg.get('slot_attention', {})
    
    # Temporal propagation
    temporal_cfg = model_cfg.get('temporal_propagation', {})
    
    # Canonical mode
    canonical_mode = config.get('canonical_mode', 'first_frame')
    
    # Deformation
    deform_cfg = model_cfg.get('deformation', {})
    
    # Decoder
    decoder_cfg = model_cfg.get('decoder', {})
    
    # Slot memory (Stage 2)
    memory_cfg = model_cfg.get('slot_memory', {})
    
    return UnifiedSlotEncoder(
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
        num_slots=slot_cfg.get('num_slots', 15),
        slot_dim=slot_cfg.get('slot_dim', 128),
        slot_hidden_dim=slot_cfg.get('hidden_dim', 512),
        slot_iterations=slot_cfg.get('num_iterations', 3),
        slot_learned_init=slot_cfg.get('learned_init', True),
        # Temporal propagation
        use_temporal_propagation=temporal_cfg.get('enable', True),
        propagation_confidence_threshold=temporal_cfg.get('confidence_threshold', 0.05),
        # Canonical mode
        canonical_mode=canonical_mode,
        # Deformation
        deform_type=deform_cfg.get('type', 'mlp'),
        deform_hidden_dim=deform_cfg.get('hidden_dim', None),
        deform_num_layers=deform_cfg.get('num_layers', 2),
        # Empty slot
        empty_slot_threshold=model_cfg.get('empty_slot_threshold', 0.1),
        # Decoder
        use_decoder=decoder_cfg.get('enable', True),
        decoder_type=decoder_cfg.get('type', 'mlp'),
        # Slot memory
        use_slot_memory=memory_cfg.get('enable', False),
        memory_len=memory_cfg.get('memory_len', 10),
        uncovered_threshold=memory_cfg.get('uncovered_threshold', 0.1),
        # Differentiated iterations
        slot_iterations_first=slot_cfg.get('num_iterations_first', slot_cfg.get('num_iterations', 3)),
        slot_iterations_other=slot_cfg.get('num_iterations_other', 2),
    )
