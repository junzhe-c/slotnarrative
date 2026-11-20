"""
Feature decoder for slot representations.

Used for reconstruction loss to prevent slot collapse.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


class SlotDecoder(nn.Module):
    """
    Decode slots back to patch features for reconstruction loss.
    
    Uses cross-attention: queries are patch positions, keys/values are slots.
    This forces slots to contain information needed to reconstruct the input.
    
    Args:
        slot_dim: Dimension of slot representations
        output_dim: Dimension of output features (should match vision encoder)
        num_patches: Number of output patches
        hidden_dim: Hidden dimension for MLP
        num_heads: Number of attention heads
    """
    
    def __init__(
        self,
        slot_dim: int = 256,
        output_dim: int = 768,
        num_patches: int = 196,
        hidden_dim: int = 512,
        num_heads: int = 8,
    ):
        super().__init__()
        
        self.slot_dim = slot_dim
        self.output_dim = output_dim
        self.num_patches = num_patches
        self.num_heads = num_heads
        self.head_dim = slot_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Learnable position queries
        self.position_queries = nn.Parameter(
            torch.randn(1, num_patches, slot_dim) * 0.02
        )
        
        # Cross attention layers
        self.norm_q = nn.LayerNorm(slot_dim)
        self.norm_kv = nn.LayerNorm(slot_dim)
        
        self.q_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.k_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.v_proj = nn.Linear(slot_dim, slot_dim, bias=False)
        self.out_proj = nn.Linear(slot_dim, slot_dim)
        
        # Output MLP
        self.mlp = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
    
    def forward(
        self, 
        slots: torch.Tensor,
        num_patches: Optional[int] = None,
        return_aux: bool = False,
    ) -> torch.Tensor:
        """
        Decode slots to patch features.
        
        Args:
            slots: Slot representations (B, K, D) or (B, T, K, D)
            num_patches: Optional number of output patches (for variable size)
            
        Returns:
            Reconstructed features:
                (B, N, D_out) if input is (B, K, D)
                (B, T, N, D_out) if input is (B, T, K, D)
        """
        # Handle temporal dimension
        has_temporal = slots.dim() == 4
        if has_temporal:
            B, T, K, D = slots.shape
            slots = slots.reshape(B * T, K, D)
        else:
            B, K, D = slots.shape
            T = 1
        
        # Get position queries
        N = num_patches or self.num_patches
        queries = self.position_queries[:, :N, :].expand(B * T, -1, -1)
        
        # Cross attention
        q = self.q_proj(self.norm_q(queries))
        k = self.k_proj(self.norm_kv(slots))
        v = self.v_proj(self.norm_kv(slots))
        
        # Reshape for multi-head attention
        q = q.reshape(B * T, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B * T, K, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B * T, K, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention over slots for each patch/query: (BT, heads, N, K)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        # Aggregate
        out = (attn @ v).transpose(1, 2).reshape(B * T, N, self.slot_dim)
        out = self.out_proj(out)
        
        # Residual with queries
        out = out + queries
        
        # MLP to output dimension
        out = self.mlp(out)
        
        # Reshape if temporal
        decoder_masks = attn.mean(dim=1).transpose(1, 2).contiguous()  # (BT, K, N)
        if has_temporal:
            out = out.reshape(B, T, N, self.output_dim)
            decoder_masks = decoder_masks.reshape(B, T, K, N)
        
        if return_aux:
            return out, {'decoder_masks': decoder_masks}
        return out


class BroadcastDecoder(nn.Module):
    """
    Simple broadcast decoder.
    
    Each slot broadcasts its representation to all positions, then
    positions are combined via learned mixing weights.
    
    Simpler alternative to SlotDecoder, but may be less expressive.
    
    Args:
        slot_dim: Dimension of slot representations
        output_dim: Dimension of output features
        num_patches: Number of output patches
        hidden_dim: Hidden dimension for MLP
    """
    
    def __init__(
        self,
        slot_dim: int = 256,
        output_dim: int = 768,
        num_patches: int = 196,
        hidden_dim: int = 512,
    ):
        super().__init__()
        
        self.num_patches = num_patches
        
        # Position encoding
        self.position_encoding = nn.Parameter(
            torch.randn(1, num_patches, slot_dim) * 0.02
        )
        
        # Slot projection
        self.slot_proj = nn.Linear(slot_dim, slot_dim)
        
        # Mixing MLP
        self.mix_mlp = nn.Sequential(
            nn.LayerNorm(slot_dim * 2),
            nn.Linear(slot_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        
        # Output MLP
        self.output_mlp = nn.Sequential(
            nn.LayerNorm(slot_dim),
            nn.Linear(slot_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
    
    def forward(
        self, 
        slots: torch.Tensor,
        num_patches: Optional[int] = None,
        return_aux: bool = False,
    ) -> torch.Tensor:
        """
        Decode slots to patch features.
        
        Args:
            slots: (B, K, D) or (B, T, K, D)
            
        Returns:
            Reconstructed features (B, N, D_out) or (B, T, N, D_out)
        """
        has_temporal = slots.dim() == 4
        if has_temporal:
            B, T, K, D = slots.shape
            slots = slots.reshape(B * T, K, D)
        else:
            B = slots.shape[0]
            T = 1
            K = slots.shape[1]
            D = slots.shape[2]
        
        N = num_patches or self.num_patches
        
        # Get position encoding
        pos = self.position_encoding[:, :N, :].expand(B * T, -1, -1)  # (B*T, N, D)
        
        # Project slots
        slots_proj = self.slot_proj(slots)  # (B*T, K, D)
        
        # Broadcast slots to all positions
        slots_broadcast = slots_proj.unsqueeze(1).expand(-1, N, -1, -1)  # (B*T, N, K, D)
        pos_broadcast = pos.unsqueeze(2).expand(-1, -1, K, -1)  # (B*T, N, K, D)
        
        # Compute mixing weights
        combined = torch.cat([slots_broadcast, pos_broadcast], dim=-1)  # (B*T, N, K, 2D)
        mix_weights = self.mix_mlp(combined).squeeze(-1)  # (B*T, N, K)
        mix_weights = F.softmax(mix_weights, dim=-1)
        
        # Mix slots
        mixed = (mix_weights.unsqueeze(-1) * slots_broadcast).sum(dim=2)  # (B*T, N, D)
        
        # Output MLP
        out = self.output_mlp(mixed)
        
        decoder_masks = mix_weights.transpose(1, 2).contiguous()  # (BT, K, N)
        if has_temporal:
            out = out.reshape(B, T, N, -1)
            decoder_masks = decoder_masks.reshape(B, T, K, N)
        
        if return_aux:
            return out, {'decoder_masks': decoder_masks}
        return out


class MLPDecoder(nn.Module):
    """
    MLP Decoder (官方实现).
    
    每个slot独立解码到每个位置，然后用softmax混合。
    
    官方实现:
    ```python
    self.mlp = networks.MLP(inp_dim, outp_dim + 1, hidden_dims, activation="relu")
    self.pos_emb = nn.Parameter(torch.randn(1, 1, n_patches, inp_dim) * inp_dim**-0.5)
    
    slots = slots.view(bs, n_slots, 1, dims).expand(bs, n_slots, pos_emb.shape[2], dims)
    slots = slots + pos_emb
    recons, alpha = self.mlp(slots).split((self.outp_dim, 1), dim=-1)
    masks = torch.softmax(alpha, dim=1)
    recon = torch.sum(recons * masks, dim=1)
    ```
    
    Args:
        slot_dim: Dimension of slot representations
        output_dim: Dimension of output features
        hidden_dims: List of hidden dimensions (官方默认 [1024, 1024, 1024])
        num_patches: Number of patch positions
    """
    
    def __init__(
        self,
        slot_dim: int = 256,
        output_dim: int = 768,
        hidden_dims: Optional[list] = None,
        hidden_dim: int = 512,  # 保持兼容
        num_patches: Optional[int] = None,
    ):
        super().__init__()
        
        if num_patches is None:
            raise ValueError("MLPDecoder requires num_patches to be specified")
        
        self.output_dim = output_dim
        self.num_patches = num_patches
        
        # Hidden dims: 官方默认 [1024, 1024, 1024]
        if hidden_dims is None:
            hidden_dims = [hidden_dim, hidden_dim]
        
        # 构建MLP (官方用ReLU，不用LayerNorm在开头)
        layers = []
        in_dim = slot_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU(inplace=True))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, output_dim + 1))  # +1 for alpha
        
        self.mlp = nn.Sequential(*layers)
        
        # Position embedding: (1, 1, n_patches, slot_dim)
        # 官方: torch.randn(...) * inp_dim**-0.5
        self.pos_emb = nn.Parameter(
            torch.randn(1, 1, num_patches, slot_dim) * (slot_dim ** -0.5)
        )
    
    def forward(
        self, 
        slots: torch.Tensor,
        num_patches: Optional[int] = None,
        return_aux: bool = False,
    ) -> torch.Tensor:
        """
        Decode slots to patch features.
        
        Args:
            slots: (B, K, D) or (B, T, K, D) slot representations
            num_patches: Optional number of patches
            
        Returns:
            Reconstructed features: (B, P, D_out) or (B, T, P, D_out)
        """
        has_temporal = slots.dim() == 4
        if has_temporal:
            B, T, K, D = slots.shape
            slots = slots.reshape(B * T, K, D)
        else:
            B = slots.shape[0]
            T = 1
            K = slots.shape[1]
            D = slots.shape[2]
        
        # Get position embedding
        target_patches = num_patches if num_patches is not None else self.num_patches
        pos_emb = self.pos_emb
        
        # Expand slots: (B*T, K, D) -> (B*T, K, P, D)
        slots_expanded = slots.view(B * T, K, 1, D).expand(B * T, K, pos_emb.shape[2], D)
        
        # Add position embedding: (B*T, K, P, D)
        slots_with_pos = slots_expanded + pos_emb
        
        # MLP forward: (B*T, K, P, D) -> (B*T, K, P, output_dim + 1)
        mlp_out = self.mlp(slots_with_pos)
        
        # Split into reconstruction and alpha
        recons, alpha = mlp_out.split((self.output_dim, 1), dim=-1)
        
        # Compute masks using softmax over slots
        masks = torch.softmax(alpha, dim=1)
        
        # Weighted sum over slots: (B*T, P, output_dim)
        recon = torch.sum(recons * masks, dim=1)
        
        decoder_masks = masks.squeeze(-1).contiguous()  # (BT, K, P)
        # Reshape if temporal
        if has_temporal:
            recon = recon.reshape(B, T, -1, self.output_dim)
            decoder_masks = decoder_masks.reshape(B, T, K, -1)
        
        if return_aux:
            return recon, {'decoder_masks': decoder_masks}
        return recon


class DinosaurDecoder(nn.Module):
    """
    DINOSAUR-style multi-layer Transformer decoder.

    Reference: Seitzer et al., "Bridging the Gap to Real-World Object-Centric
    Learning", ICLR 2023. https://arxiv.org/abs/2209.14860

    Difference vs SlotDecoder (above):
        - Multi-layer TransformerDecoder (default 4 layers) with self-attn
          on patch queries + cross-attn over slots, vs SlotDecoder's single
          cross-attn block.
        - Pre-LN (norm_first=True) for bf16 training stability.
        - Separate hidden_dim from slot_dim (slot_dim can be 1024,
          hidden_dim stays 512 to keep params small).

    Used as Stage 1 reconstruction head when training SA on real video with
    DINOSAUR + SlotContrast objective. The reconstruction target is the
    frozen backbone's patch features (e.g. SigLIP-SO400M, output_dim=1152).
    """

    def __init__(
        self,
        slot_dim: int = 1024,
        output_dim: int = 1152,
        num_patches: int = 729,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_mult: int = 4,
        dropout: float = 0.0,
        pos_embed_init_scale: float = 0.02,
        pos_embed_freeze: bool = False,
        **_unused,
    ):
        super().__init__()
        self.slot_dim = slot_dim
        self.output_dim = output_dim
        self.num_patches = num_patches
        self.hidden_dim = hidden_dim

        # Learnable per-patch position queries.
        # Reducing ``pos_embed_init_scale`` weakens the decoder's spatial
        # shortcut (slot k -> patch position k), which is one of the main
        # causes of positional slot collapse on real video. Recommended:
        #   0.02   (default, original Dinosaur init)
        #   1e-4   (near-zero init, decoder must learn pos info via slots)
        # Setting ``pos_embed_freeze=True`` keeps pos_embed at init (ablation).
        self.pos_embed = nn.Parameter(
            torch.randn(1, num_patches, hidden_dim) * pos_embed_init_scale
        )
        if pos_embed_freeze:
            self.pos_embed.requires_grad_(False)

        # Project slots into decoder width before cross-attention.
        self.slot_proj = nn.Linear(slot_dim, hidden_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * ffn_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, output_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.slot_proj.weight)
        if self.slot_proj.bias is not None:
            nn.init.zeros_(self.slot_proj.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        slots: torch.Tensor,
        num_patches: Optional[int] = None,
        return_aux: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            slots: (B, K, D) or (B, T, K, D)
            num_patches: ignored; kept for API parity with SlotDecoder.

        Returns:
            (B, N, D_out) or (B, T, N, D_out)
        """
        has_temporal = slots.dim() == 4
        if has_temporal:
            B, T, K, D = slots.shape
            slots_flat = slots.reshape(B * T, K, D)
        else:
            B, K, D = slots.shape
            T = 1
            slots_flat = slots

        memory = self.slot_proj(slots_flat)                       # (BT, K, H)
        queries = self.pos_embed.expand(slots_flat.shape[0], -1, -1)  # (BT, N, H)
        x = self.decoder(tgt=queries, memory=memory)              # (BT, N, H)
        x = self.out_norm(x)
        out = self.out_proj(x)                                    # (BT, N, D_out)

        # Decoder-side masks for SRL. TransformerDecoder does not expose
        # cross-attention weights, so we build a stable proxy from final patch
        # states and slot memory in the same decoder hidden space. The masks are
        # normalized over slots for each patch: (BT, K, N), sum_K=1.
        patch_norm = F.normalize(x, dim=-1)
        memory_norm = F.normalize(memory, dim=-1)
        mask_logits = torch.einsum('bnh,bkh->bkn', patch_norm, memory_norm) / math.sqrt(self.hidden_dim)
        decoder_masks = F.softmax(mask_logits, dim=1)
        decoder_features = x

        if has_temporal:
            out = out.reshape(B, T, -1, self.output_dim)
            decoder_masks = decoder_masks.reshape(B, T, K, -1)
            decoder_features = decoder_features.reshape(B, T, -1, self.hidden_dim)
        if return_aux:
            return out, {'decoder_masks': decoder_masks, 'decoder_features': decoder_features}
        return out


def build_decoder(
    name: str = "slot",
    slot_dim: int = 256,
    output_dim: int = 768,
    num_patches: int = 196,
    **kwargs,
) -> nn.Module:
    """Build a decoder module."""
    if name == "slot":
        return SlotDecoder(slot_dim, output_dim, num_patches, **kwargs)
    elif name == "broadcast":
        return BroadcastDecoder(slot_dim, output_dim, num_patches, **kwargs)
    elif name == "mlp":
        return MLPDecoder(slot_dim, output_dim, num_patches=num_patches, **kwargs)
    elif name == "dinosaur":
        return DinosaurDecoder(slot_dim, output_dim, num_patches, **kwargs)
    else:
        raise ValueError(f"Unknown decoder: {name}")