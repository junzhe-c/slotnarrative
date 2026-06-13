"""
Slot Video Encoder - Complete model for Stage 1.

Architecture based on SlotContrast paper:
    "Temporally Consistent Object-Centric Learning by Contrasting Slots" (CVPR 2025)

Key components:
1. Frozen vision encoder (SigLIP/DINOv2) → g_t
2. Feature adapter MLP g_ψ → h_t = g_ψ(g_t)
3. (Optional) X-T/Y-T Encoder for spatiotemporal trajectory modeling
4. Recurrent Slot Attention:
   - Grouping Module C_θ: S^c_t = C_θ(h_t, S^p_{t-1})
   - Predictor Module P_ω: S^p_t = P_ω(S^c_t)
5. Decoder: reconstructs h_t from S^c_t
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, Any
from contextlib import nullcontext
import math

from .vision_encoder.frozen_encoder import build_vision_encoder
from .slot_modules.slot_attention import SlotAttention
from .decoder.feature_decoder import build_decoder
from .temporal.xt_yt_attention import XTYTFeatureEncoder


class FeatureAdapter(nn.Module):
    """
    Feature adapter MLP g_ψ that transforms frozen encoder features
    for object-centric grouping.
    
    论文公式 (2): h_t = g_ψ(g_t)
    
    Args:
        input_dim: Dimension of frozen encoder features
        output_dim: Dimension of adapted features
        hidden_dim: Hidden dimension of MLP (default: input_dim)
        num_layers: Number of MLP layers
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
            # First layer
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.GELU())
            
            # Middle layers
            for _ in range(num_layers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(nn.GELU())
            
            # Last layer
            layers.append(nn.Linear(hidden_dim, output_dim))
        
        layers.append(nn.LayerNorm(output_dim))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Frozen encoder features (B, N, D_in)
        Returns:
            Adapted features (B, N, D_out)
        """
        return self.mlp(x)


class SlotPredictor(nn.Module):
    """
    Predictor Module P_ω that captures temporal and spatial interactions
    between slots.
    
    论文公式 (3): S^p_t = P_ω(S^c_t)
    
    This is applied after the grouping module at each timestep.
    The output S^p_t is used to initialize slots for the next timestep.
    
    Args:
        slot_dim: Dimension of slot representations
        num_heads: Number of attention heads
        num_layers: Number of transformer layers
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        slot_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        
        self.layers = nn.ModuleList()
        
        for _ in range(num_layers):
            self.layers.append(
                PredictorBlock(
                    dim=slot_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                    mlp_ratio=mlp_ratio,
                )
            )
        
        self.norm = nn.LayerNorm(slot_dim)
    
    def forward(self, slots: torch.Tensor) -> torch.Tensor:
        """
        Args:
            slots: S^c_t from grouping module (B, K, D)
        Returns:
            S^p_t for next timestep initialization (B, K, D)
        """
        for layer in self.layers:
            slots = layer(slots)
        
        return self.norm(slots)


class PredictorBlock(nn.Module):
    """
    Single transformer block for the predictor.
    
    Implements self-attention among slots to capture spatial interactions.
    """
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, K, D)
        Returns:
            (B, K, D)
        """
        # Self-attention with residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        
        return x


class SlotVideoEncoder(nn.Module):
    """
    Slot-based Video Encoder for object-centric representation learning.
    
    Implements the Recurrent Slot Attention architecture from SlotContrast:
    
    For each frame t:
        1. Extract frozen features: g_t = f(x_t)
        2. Adapt features: h_t = g_ψ(g_t)  
        3. (Optional) X-T/Y-T attention for trajectory modeling
        4. Grouping: S^c_t = C_θ(h_t, S^p_{t-1})
        5. Prediction: S^p_t = P_ω(S^c_t)
        6. Decode: reconstruction from S^c_t
    
    S^c_t is used for decoding, S^p_t is passed to next timestep.
    
    Args:
        vision_encoder_*: Vision encoder configuration
        num_slots: Number of object slots K
        slot_dim: Dimension of slot representations
        slot_iterations_first: SA iterations for first frame (default: 3)
        slot_iterations_other: SA iterations for subsequent frames (default: 2)
        predictor_layers: Number of layers in predictor P_ω
        use_feature_adapter: Whether to use feature adapter g_ψ
        use_xtyt_encoder: Whether to use X-T/Y-T spatiotemporal encoder
        xtyt_*: X-T/Y-T encoder configuration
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
        # X-T/Y-T Encoder (NEW)
        use_xtyt_encoder: bool = False,
        xtyt_num_layers: int = 2,
        xtyt_num_heads: int = 8,
        xtyt_dropout: float = 0.0,
        xtyt_fusion: str = 'sequential',
        # Slot attention (Grouping Module C_θ)
        num_slots: int = 8,
        slot_dim: int = 256,
        slot_hidden_dim: int = 512,
        slot_iterations: int = 3,
        slot_iterations_first: int = 3,
        slot_iterations_other: int = 2,
        slot_learned_init: bool = True,
        # Predictor (P_ω)
        predictor_layers: int = 1,
        predictor_heads: int = 4,
        # Decoder
        use_decoder: bool = True,
        decoder_type: str = "mlp",
        decoder_hidden_dim: int = 1024,
        decoder_hidden_dims: Optional[list] = None,
        decoder_num_layers: int = 4,
        decoder_num_heads: int = 8,
        decoder_ffn_mult: int = 4,
        decoder_dropout: float = 0.0,
        decoder_pos_embed_init_scale: float = 0.02,
        decoder_pos_embed_freeze: bool = False,
        # Slot initialization mode (overrides slot_learned_init):
        #   None / "learned_fixed":  current behavior (each slot has its own
        #                            learned vector, no noise)
        #   "learned_random":        slot_learned_init=False path
        #   "shared_stochastic":     all slots share one (mu, log_sigma) and
        #                            are sampled per step (breaks positional
        #                            slot-index anchoring)
        slot_init_mode: Optional[str] = None,
    ):
        super().__init__()
        
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.slot_iterations_first = slot_iterations_first
        self.slot_iterations_other = slot_iterations_other
        
        # ============================================
        # 1. Build frozen vision encoder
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
        
        # Compute spatial size for X-T/Y-T encoder
        self.spatial_size = int(math.sqrt(self.num_patches))
        
        # ============================================
        # 2. Feature adapter g_ψ (论文公式 2)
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
        
        # ============================================
        # 2.5 X-T/Y-T Encoder (NEW - Optional)
        # ============================================
        self.use_xtyt_encoder = use_xtyt_encoder
        if use_xtyt_encoder:
            self.xtyt_encoder = XTYTFeatureEncoder(
                dim=sa_input_dim,
                num_layers=xtyt_num_layers,
                num_heads=xtyt_num_heads,
                dropout=xtyt_dropout,
                spatial_size=self.spatial_size,
                fusion=xtyt_fusion,
            )
        else:
            self.xtyt_encoder = None
        
        # ============================================
        # 3. Grouping Module C_θ (Slot Attention)
        # ============================================
        self.slot_attention = SlotAttention(
            num_slots=num_slots,
            input_dim=sa_input_dim,
            slot_dim=slot_dim,
            hidden_dim=slot_hidden_dim,
            num_iterations=slot_iterations,
            learned_init=slot_learned_init,
            init_mode=slot_init_mode,
        )
        
        # ============================================
        # 4. Predictor Module P_ω
        # ============================================
        self.predictor = SlotPredictor(
            slot_dim=slot_dim,
            num_heads=predictor_heads,
            num_layers=predictor_layers,
        )
        
        # ============================================
        # 5. Decoder (reconstructs g_t from S^c_t)
        # ============================================
        # 官方实现：Decoder重建原始vision encoder特征，而不是adapted特征
        # 这创造了关键的信息瓶颈：
        #   - Input: N × vision_dim (576 × 1152 = 663,552)
        #   - Bottleneck: K × slot_dim (11 × 64 = 704)
        #   - Output: N × vision_dim (576 × 1152 = 663,552)
        #   - 压缩比: ~942:1
        # 如果重建adapted_features (64维)，压缩比只有~52:1，太容易了！
        self.use_decoder = use_decoder
        if use_decoder:
            self.decoder = build_decoder(
                name=decoder_type,
                slot_dim=slot_dim,
                output_dim=self.vision_dim,
                num_patches=self.num_patches,
                hidden_dim=decoder_hidden_dim,
                hidden_dims=decoder_hidden_dims,
                num_layers=decoder_num_layers,
                num_heads=decoder_num_heads,
                ffn_mult=decoder_ffn_mult,
                dropout=decoder_dropout,
                pos_embed_init_scale=decoder_pos_embed_init_scale,
                pos_embed_freeze=decoder_pos_embed_freeze,
            )
        else:
            self.decoder = None
    
    def encode_frames(
        self, 
        frames: torch.Tensor,
        return_features: bool = False,
        scene_cut_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Encode video frames to slot representations using Recurrent Slot Attention.
        
        论文架构:
            t=1: h_1 → C_θ(h_1, learned_init) → S^c_1 → P_ω → S^p_1
            t=2: h_2 → C_θ(h_2, S^p_1) → S^c_2 → P_ω → S^p_2
            ...
        
        Args:
            frames: Video frames (B, T, C, H, W)
            return_features: Whether to return intermediate features
            scene_cut_mask: Optional bool tensor (B, T-1). True means the
                transition from frame t to t+1 is a hard cut; recurrent slot
                initialization is reset for that sample at the next frame.
            
        Returns:
            Dictionary with:
                - 'slots': S^c (used for decoding) (B, T, K, D)
                - 'slots_pred': S^p (predicted for next frame) (B, T, K, D)
                - 'features': h_t (adapted features) if return_features
                - 'attention': attention weights (B, T, K, N)
        """
        B, T, C, H, W = frames.shape
        device = frames.device

        if scene_cut_mask is not None:
            scene_cut_mask = scene_cut_mask.to(device=device, dtype=torch.bool)
            if scene_cut_mask.dim() == 1:
                scene_cut_mask = scene_cut_mask.unsqueeze(0).expand(B, -1)
            if scene_cut_mask.shape[0] != B:
                raise ValueError(
                    f"scene_cut_mask batch dimension mismatch: got {scene_cut_mask.shape}, expected B={B}"
                )
            # Allow callers to pass longer masks; trim to the actual sequence.
            scene_cut_mask = scene_cut_mask[:, : max(T - 1, 0)]
        
        # ============================================
        # Step 1: Extract frozen vision features g_t
        # ============================================
        frames_flat = frames.reshape(B * T, C, H, W)
        
        grad_context = torch.no_grad() if self.vision_encoder_frozen else nullcontext()
        with grad_context:
            vision_features = self.vision_encoder(frames_flat)  # (B*T, N, D_v)
        
        N, D_v = vision_features.shape[1], vision_features.shape[2]
        vision_features = vision_features.reshape(B, T, N, D_v)
        
        # ============================================
        # Step 2: Adapt features h_t = g_ψ(g_t)
        # ============================================
        if self.use_feature_adapter:
            # Process all frames at once for efficiency
            adapted_features = self.feature_adapter(
                vision_features.reshape(B * T, N, D_v)
            ).reshape(B, T, N, self.slot_dim)
        else:
            adapted_features = vision_features
        
        # ============================================
        # Step 2.5: X-T/Y-T Encoder (Optional)
        # ============================================
        if self.use_xtyt_encoder and self.xtyt_encoder is not None:
            # Apply X-T/Y-T attention across all frames jointly
            # Input: (B, T, N, D) where N = H * W
            adapted_features = self.xtyt_encoder(adapted_features)
        
        # ============================================
        # Step 3 & 4: Recurrent Slot Attention
        # ============================================
        slots_grouped_list = []  # S^c_t for each frame (used for decoder)
        slots_pred_list = []     # S^p_t for each frame
        attention_list = []      # pre-norm (slot-competitive, sum_k=1) — for segmentation
        attention_norm_list = []  # post-norm (patch-distribution, sum_n=1) — for observation
        
        slots_pred = None  # S^p_{t-1} for recurrence
        
        for t in range(T):
            h_t = adapted_features[:, t]  # (B, N, D)
            
            # Grouping Module C_θ
            if t == 0:
                # First frame: use learned initialization, more iterations
                init_slots = None
                n_iters = self.slot_iterations_first
            else:
                # Subsequent frames: use S^p_{t-1}, unless a scene cut tells us
                # the previous slot state belongs to a different shot. In that
                # case reset only the affected samples in the batch.
                init_slots = slots_pred
                n_iters = self.slot_iterations_other
                if scene_cut_mask is not None and scene_cut_mask.numel() > 0:
                    cut_t = scene_cut_mask[:, t - 1] if (t - 1) < scene_cut_mask.shape[1] else None
                    if cut_t is not None and bool(cut_t.any()):
                        learned_slots = self.slot_attention._init_slots(B, device, h_t.dtype)
                        init_slots = torch.where(cut_t.view(B, 1, 1), learned_slots, slots_pred)
                        # If the whole mini-batch has a cut at this transition,
                        # use the first-frame iteration count. For mixed batches
                        # we keep a single cheaper iteration count for simplicity.
                        if bool(cut_t.all()):
                            n_iters = self.slot_iterations_first

            slots_grouped, attn_pre, attn_post = self.slot_attention(
                h_t,
                slots=init_slots,
                num_iterations=n_iters,
                return_attention=True,
            )
            
            # Predictor Module P_ω
            slots_pred = self.predictor(slots_grouped)
            
            # Store results
            slots_grouped_list.append(slots_grouped)
            slots_pred_list.append(slots_pred)
            attention_list.append(attn_pre)
            attention_norm_list.append(attn_post)
        
        # Stack along time dimension
        slots_grouped = torch.stack(slots_grouped_list, dim=1)  # (B, T, K, D)
        slots_pred = torch.stack(slots_pred_list, dim=1)        # (B, T, K, D)
        attention = torch.stack(attention_list, dim=1)          # (B, T, K, N) sum_k=1
        attention_normalized = torch.stack(attention_norm_list, dim=1)  # (B, T, K, N) sum_n=1
        
        outputs = {
            'slots': slots_grouped,      # S^c - for decoding
            'slots_pred': slots_pred,    # S^p - for temporal consistency loss
            'attention': attention,                       # slot-competitive, for argmax/segmentation
            'attention_normalized': attention_normalized,  # patch-normalized, for observation extraction
        }
        if scene_cut_mask is not None:
            outputs['scene_cut_mask'] = scene_cut_mask
        
        if return_features:
            outputs['features'] = adapted_features
            outputs['vision_features'] = vision_features
        
        return outputs
    
    def decode(self, slots: torch.Tensor, return_aux: bool = False) -> torch.Tensor:
        """
        Decode slots back to feature space.
        
        Args:
            slots: S^c slot representations (B, T, K, D)
            
        Returns:
            Reconstructed features (B, T, N, D_feat)
        """
        if self.decoder is None:
            raise ValueError("Decoder not initialized. Set use_decoder=True.")
        
        try:
            return self.decoder(slots, num_patches=self.num_patches, return_aux=return_aux)
        except TypeError:
            # Backward compatibility for older decoder implementations.
            return self.decoder(slots, num_patches=self.num_patches)
    
    def forward(
        self,
        frames: torch.Tensor,
        return_features: bool = False,
        return_reconstruction: bool = False,
        scene_cut_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            frames: Video frames (B, T, C, H, W)
            return_features: Return adapted features h_t
            return_reconstruction: Return decoded features
            scene_cut_mask: Optional bool tensor (B, T-1) used to reset recurrent
                slot initialization across hard cuts.
            
        Returns:
            Dictionary with:
                - 'slots': S^c (B, T, K, D) - for decoding
                - 'slots_pred': S^p (B, T, K, D) - for next frame prediction
                - 'attention': (B, T, K, N) attention weights
                - 'features': (B, T, N, D) adapted features (optional)
                - 'vision_features': (B, T, N, D_v) original encoder features (optional)
                - 'reconstruction': (B, T, N, D_v) decoded features (optional)
                - 'reconstruction_target': (B, T, N, D_v) target for reconstruction loss
        """
        # Encode
        outputs = self.encode_frames(
            frames, 
            return_features=return_features or return_reconstruction,
            scene_cut_mask=scene_cut_mask,
        )
        
        # Decode if requested
        if return_reconstruction and self.decoder is not None:
            dec_out = self.decode(outputs['slots'], return_aux=True)
            if isinstance(dec_out, tuple):
                reconstruction, decoder_aux = dec_out
                if isinstance(decoder_aux, dict):
                    outputs.update(decoder_aux)
            else:
                reconstruction = dec_out
            outputs['reconstruction'] = reconstruction
            # 重要：reconstruction target 是原始 vision_features，不是 adapted_features
            outputs['reconstruction_target'] = outputs['vision_features']
        
        return outputs
    
    def get_slot_attention_weights(
        self,
        frames: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get slot attention weights for visualization.
        
        Args:
            frames: (B, T, C, H, W)
            
        Returns:
            Attention weights (B, T, K, N)
        """
        with torch.no_grad():
            outputs = self.encode_frames(frames)
        
        return outputs['attention']


def build_slot_video_encoder(config: Dict[str, Any]) -> SlotVideoEncoder:
    """
    Build SlotVideoEncoder from config.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        SlotVideoEncoder instance
    """
    model_cfg = config.get('model', config)
    
    # Vision encoder config
    vision_cfg = model_cfg.get('vision_encoder', {})
    vision_encoder_name = vision_cfg.get('name', 'siglip')
    vision_encoder_model = vision_cfg.get('checkpoint', 'google/siglip-so400m-patch14-384')
    vision_encoder_freeze = vision_cfg.get('freeze', True)
    vision_encoder_kwargs = vision_cfg.get('kwargs', {})
    
    # Feature adapter config
    adapter_cfg = model_cfg.get('feature_adapter', {})
    use_feature_adapter = adapter_cfg.get('enable', True)
    adapter_hidden_dim = adapter_cfg.get('hidden_dim', None)
    adapter_num_layers = adapter_cfg.get('num_layers', 2)
    
    # X-T/Y-T Encoder config (NEW)
    xtyt_cfg = model_cfg.get('xtyt_encoder', {})
    use_xtyt_encoder = xtyt_cfg.get('enable', False)
    xtyt_num_layers = xtyt_cfg.get('num_layers', 2)
    xtyt_num_heads = xtyt_cfg.get('num_heads', 8)
    xtyt_dropout = xtyt_cfg.get('dropout', 0.0)
    xtyt_fusion = xtyt_cfg.get('fusion', 'sequential')
    
    # Slot attention config
    slot_cfg = model_cfg.get('slot_attention', {})
    num_slots = slot_cfg.get('num_slots', 8)
    slot_dim = slot_cfg.get('slot_dim', 256)
    slot_hidden_dim = slot_cfg.get('hidden_dim', 512)
    slot_iterations = slot_cfg.get('num_iterations', 3)
    slot_iterations_first = slot_cfg.get('num_iterations_first', slot_iterations)
    slot_iterations_other = slot_cfg.get('num_iterations_other', max(1, slot_iterations - 1))
    slot_learned_init = model_cfg.get('learned_init', {}).get('enable', True)
    
    # Predictor config
    predictor_cfg = model_cfg.get('predictor', {})
    predictor_layers = predictor_cfg.get('num_layers', 1)
    predictor_heads = predictor_cfg.get('num_heads', 4)
    
        # Decoder config
    decoder_cfg = model_cfg.get('decoder', {})
    use_decoder = decoder_cfg.get('enable', True) if decoder_cfg else True
    decoder_type = decoder_cfg.get('type', 'mlp')
    decoder_hidden_dim = decoder_cfg.get('hidden_dim', 1024)
    decoder_hidden_dims = decoder_cfg.get('hidden_dims', None)
    decoder_num_layers = decoder_cfg.get('num_layers', 4)
    decoder_num_heads = decoder_cfg.get('num_heads', 8)
    decoder_ffn_mult = decoder_cfg.get('ffn_mult', 4)
    decoder_dropout = decoder_cfg.get('dropout', 0.0)
    decoder_pos_embed_init_scale = float(decoder_cfg.get('pos_embed_init_scale', 0.02))
    decoder_pos_embed_freeze = bool(decoder_cfg.get('pos_embed_freeze', False))
    
    return SlotVideoEncoder(
        vision_encoder_name=vision_encoder_name,
        vision_encoder_model=vision_encoder_model,
        vision_encoder_freeze=vision_encoder_freeze,
        vision_encoder_kwargs=vision_encoder_kwargs,
        use_feature_adapter=use_feature_adapter,
        adapter_hidden_dim=adapter_hidden_dim,
        adapter_num_layers=adapter_num_layers,
        # X-T/Y-T Encoder
        use_xtyt_encoder=use_xtyt_encoder,
        xtyt_num_layers=xtyt_num_layers,
        xtyt_num_heads=xtyt_num_heads,
        xtyt_dropout=xtyt_dropout,
        xtyt_fusion=xtyt_fusion,
        # Slot Attention
        num_slots=num_slots,
        slot_dim=slot_dim,
        slot_hidden_dim=slot_hidden_dim,
        slot_iterations=slot_iterations,
        slot_iterations_first=slot_iterations_first,
        slot_iterations_other=slot_iterations_other,
        slot_learned_init=slot_learned_init,
        predictor_layers=predictor_layers,
        predictor_heads=predictor_heads,
        use_decoder=use_decoder,
        decoder_type=decoder_type,
        decoder_hidden_dim=decoder_hidden_dim,
        decoder_num_layers=decoder_num_layers,
        decoder_num_heads=decoder_num_heads,
        decoder_ffn_mult=decoder_ffn_mult,
        decoder_dropout=decoder_dropout,
        decoder_pos_embed_init_scale=decoder_pos_embed_init_scale,
        decoder_pos_embed_freeze=decoder_pos_embed_freeze,
        slot_init_mode=model_cfg.get('slot_attention', {}).get('init_mode', None),
    )