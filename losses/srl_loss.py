"""
Official-style SRL losses for Stage 1 object-centric video learning.

This module adapts the loss implementation from
"From Vicious to Virtuous Cycles: Synergistic Representation Learning for
Unsupervised Video Object-Centric Learning" to the SlotNarrative codebase.

The implementation keeps the official SRL structure:
  1. Slot_Redundancy_Loss-style L_reg for the early slot-specialization phase.
  2. ENCConsLoss-style contrastive refinement: decoder masks define semi-positive
     groups that denoise encoder representations.
  3. DECConsLoss-style contrastive refinement: encoder grouping masks guide
     decoder-side patch representations.

Practical differences from the released SRL code:
  * The original code is tied to the SRL config/path reader abstraction. Here the
    losses are standalone nn.Modules and accept tensors directly.
  * Real-video Stage 1 uses SigLIP + a DINOSAUR-style decoder whose encoder and
    decoder patch features may have different widths. We add small projection
    layers to map both to a shared contrast space.
  * Full N=729 patch contrast with batch=32 can be memory-heavy, so an optional
    patch subsampling path is provided. Set patch_sample_size: null to use all
    patches.
  * A scene-aware group mask can skip contrastive groups that cross hard cuts.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


_EPS = 1e-8


def _zero_like_loss(ref: torch.Tensor) -> torch.Tensor:
    return ref.sum() * 0.0


class SlotRedundancyLoss(nn.Module):
    """Official Slot_Redundancy_Loss adapted to direct tensor inputs.

    Args:
        k: Number of highly redundant slots to select per video. The selected
           slots are pushed away from overly broad/uniform attention by a KL term.

    Inputs:
        slots_attn_mask: (B, T, K, N), preferably patch-normalized per slot.
        slots:           (B, T, K, D).
    """

    def __init__(self, k: int = 5):
        super().__init__()
        self.k = int(k)

    @torch.no_grad()
    def choose_idx(self, slots_attn_mask: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        B, T, S, N = slots_attn_mask.shape
        k = min(self.k, max(S - 1, 1))

        slots_last = slots[:, -1, :, :]
        slots_norm = F.normalize(slots_last, dim=-1)
        sim = torch.matmul(slots_norm, slots_norm.transpose(-1, -2))  # (B,S,S)

        tri_i, tri_j = torch.triu_indices(S, S, offset=1, device=slots.device)
        sim_triu_base = sim[:, tri_i, tri_j]

        logN = math.log(max(N, 2))
        p = slots_attn_mask.clamp_min(_EPS)
        # Normalize over patches so KL to uniform is well-defined.
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(_EPS)
        # Official code: p.transpose(1,2) -> B,S,T,N and mean over time.
        p_stn = p.transpose(1, 2)
        ent = (p_stn * torch.log(p_stn + _EPS)).sum(dim=-1)  # B,S,T
        kl_t = ent + logN
        kl_mean = kl_t.mean(dim=-1)  # B,S

        chosen_idx_k = torch.full((B, k), -1, dtype=torch.long, device=slots.device)
        banned = torch.zeros(B, S, dtype=torch.bool, device=slots.device)
        batch_idx = torch.arange(B, device=slots.device)

        for step in range(k):
            valid_pair = (~banned[:, tri_i]) & (~banned[:, tri_j])
            sim_curr = sim_triu_base.masked_fill(~valid_pair, float("-inf"))
            has_any = valid_pair.any(dim=1)
            if not bool(has_any.any()):
                break

            best_pair = sim_curr.argmax(dim=1)
            best_pair = torch.where(has_any, best_pair, torch.zeros_like(best_pair))
            i_idx = tri_i[best_pair]
            j_idx = tri_j[best_pair]

            kl_i = kl_mean[batch_idx, i_idx]
            kl_j = kl_mean[batch_idx, j_idx]
            # Match the official idea: when two slots are very similar, choose
            # the less specialized one (smaller KL to uniform) for regularizing.
            chosen = torch.where(kl_i <= kl_j, i_idx, j_idx)
            chosen = torch.where(has_any, chosen, torch.full_like(chosen, -1))
            chosen_idx_k[:, step] = chosen

            upd = has_any & (chosen >= 0)
            if bool(upd.any()):
                banned[upd, chosen[upd]] = True

        return chosen_idx_k

    def forward(self, slots_attn_mask: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        if slots_attn_mask.dim() != 4:
            raise ValueError(f"slots_attn_mask must be [B,T,K,N], got {slots_attn_mask.shape}")
        B, T, S, N = slots_attn_mask.shape
        if S < 2:
            return _zero_like_loss(slots_attn_mask)

        chosen_idx_k = self.choose_idx(slots_attn_mask, slots)
        k = chosen_idx_k.shape[1]
        valid = chosen_idx_k >= 0
        safe_idx = chosen_idx_k.clamp(min=0)

        gather_idx = safe_idx[:, None, :, None].expand(B, T, k, N)
        p = slots_attn_mask.clamp_min(_EPS)
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(_EPS)
        sel = torch.gather(p, dim=2, index=gather_idx)

        logN = math.log(max(N, 2))
        kl = (sel * (torch.log(sel + _EPS) + logN)).sum(dim=-1)  # B,T,k
        valid_btk = valid[:, None, :].expand(B, T, k)
        kl = torch.where(valid_btk, kl, torch.zeros_like(kl))
        denom = valid_btk.sum(dim=-1).clamp(min=1)
        kl_mean_per_bt = kl.sum(dim=-1) / denom
        return kl_mean_per_bt.sum() / max(B * T, 1)


class DECConsLoss(nn.Module):
    """Official DECConsLoss adapted to tensors.

    Decoder-side trainable features are contrasted against encoder-side criterion
    features. Encoder grouping masks define semi-positive patch groups, while
    identical patch indices provide strict positives.
    """

    def __init__(
        self,
        temperature: float = 0.1,
        base_temperature: float = 0.07,
        group_frame: int = 2,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.base_temperature = float(base_temperature)
        self.group_frame = int(group_frame)

    def forward(
        self,
        feat_trainable: torch.Tensor,
        feat_criterion: torch.Tensor,
        grp_masks: torch.Tensor,
        group_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = feat_trainable.device
        B, T, N, C = feat_trainable.shape
        g = max(1, self.group_frame)
        T_eff = (T // g) * g
        if T_eff == 0:
            return _zero_like_loss(feat_trainable)

        feat_trainable = feat_trainable[:, :T_eff]
        feat_criterion = feat_criterion[:, :T_eff]
        grp_masks = grp_masks[:, :T_eff]

        feat_trainable = F.normalize(feat_trainable, p=2, dim=-1)
        feat_criterion = F.normalize(feat_criterion, p=2, dim=-1)

        G = T_eff // g
        M = g * N
        feat_trainable = feat_trainable.reshape(B, G, M, C).reshape(B * G, M, C)
        feat_criterion = feat_criterion.reshape(B, G, M, C).reshape(B * G, M, C)

        S = grp_masks.size(-2)
        grp_arg = torch.argmax(grp_masks.reshape(B * T_eff, S, N), dim=1)
        grp_arg = grp_arg.reshape(B, G, M).reshape(B * G, M)
        semi_pos_mask = grp_arg.unsqueeze(-1) == grp_arg.unsqueeze(-2)

        # Official DECCons includes the diagonal in the semi-positive mask and
        # also uses identical patch indices as strict positives.
        eye = torch.eye(M, dtype=torch.bool, device=device).unsqueeze(0)
        semi_pos_mask = semi_pos_mask | eye
        pos_mask = eye.expand(B * G, M, M)

        if group_valid_mask is not None:
            valid = group_valid_mask[:, :G].reshape(B * G).to(device=device, dtype=torch.bool)
            if not bool(valid.any()):
                return _zero_like_loss(feat_trainable)
            feat_trainable = feat_trainable[valid]
            feat_criterion = feat_criterion[valid]
            semi_pos_mask = semi_pos_mask[valid]
            pos_mask = pos_mask[valid]

        logits = torch.matmul(feat_trainable, feat_criterion.transpose(-1, -2)) / self.temperature
        logits = logits - logits.amax(dim=-1, keepdim=True).detach()
        log_prob = logits - torch.logsumexp(logits, dim=-1, keepdim=True)

        semi_mask = semi_pos_mask.float()
        pos_mask_f = pos_mask.float()
        semi_loss = -(self.temperature / self.base_temperature) * (
            (semi_mask * log_prob).sum(-1) / semi_mask.sum(-1).clamp_min(_EPS)
        )
        pos_loss = -(self.temperature / self.base_temperature) * (
            (pos_mask_f * log_prob).sum(-1) / pos_mask_f.sum(-1).clamp_min(_EPS)
        )
        return (semi_loss + pos_loss).mean() / 2.0


class ENCConsLoss(nn.Module):
    """Official ENCConsLoss adapted to tensors.

    Encoder-side trainable features are contrasted with themselves. Decoder masks
    provide semi-positive patch groups, and top-k neighbors in decoder feature
    space provide the positive mask.
    """

    def __init__(
        self,
        temperature: float = 0.1,
        base_temperature: float = 0.07,
        topk: int = 8,
        group_frame: int = 2,
    ):
        super().__init__()
        self.temperature = float(temperature)
        self.base_temperature = float(base_temperature)
        self.topk = int(topk)
        self.group_frame = int(group_frame)

    def forward(
        self,
        feat_trainable: torch.Tensor,
        feat_criterion: torch.Tensor,
        dec_masks: torch.Tensor,
        group_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = feat_trainable.device
        B, T, N, C = feat_trainable.shape
        g = max(1, self.group_frame)
        T_eff = (T // g) * g
        if T_eff == 0:
            return _zero_like_loss(feat_trainable)

        feat_trainable = feat_trainable[:, :T_eff]
        feat_criterion = feat_criterion[:, :T_eff]
        dec_masks = dec_masks[:, :T_eff]

        feat_trainable = F.normalize(feat_trainable, p=2, dim=-1)
        feat_criterion = F.normalize(feat_criterion, p=2, dim=-1)

        G = T_eff // g
        M = g * N

        # Semi-positive mask from decoder mask assignments.
        S = dec_masks.size(-2)
        dec_arg = torch.argmax(dec_masks.reshape(B * T_eff, S, N), dim=1)
        dec_arg = dec_arg.reshape(B, G, M).reshape(B * G, M)
        semi_pos_mask = dec_arg.unsqueeze(-1) == dec_arg.unsqueeze(-2)

        # Positive mask: top-k neighbors in decoder feature criterion space.
        feat_criterion_group = feat_criterion.reshape(B, G, M, C).reshape(B * G, M, C)
        with torch.no_grad():
            selfsim = torch.matmul(feat_criterion_group, feat_criterion_group.transpose(-1, -2))
            k = min(max(1, self.topk * g), M)
            topk_values, _ = selfsim.topk(k=k, dim=-1)
            topk_value = topk_values[:, :, -1].unsqueeze(-1)
            pos_mask = selfsim >= topk_value

        feat_trainable_group = feat_trainable.reshape(B, G, M, C).reshape(B * G, M, C)

        eye = torch.eye(M, dtype=torch.bool, device=device).unsqueeze(0)
        logits_mask = ~eye
        pos_mask = pos_mask & logits_mask
        semi_pos_mask = semi_pos_mask & logits_mask

        if group_valid_mask is not None:
            valid = group_valid_mask[:, :G].reshape(B * G).to(device=device, dtype=torch.bool)
            if not bool(valid.any()):
                return _zero_like_loss(feat_trainable)
            feat_trainable_group = feat_trainable_group[valid]
            pos_mask = pos_mask[valid]
            semi_pos_mask = semi_pos_mask[valid]
            logits_mask = logits_mask.expand(B * G, M, M)[valid]
        else:
            logits_mask = logits_mask.expand(B * G, M, M)

        logits = torch.matmul(feat_trainable_group, feat_trainable_group.transpose(-1, -2)) / self.temperature
        logits = logits - logits.amax(dim=-1, keepdim=True).detach()
        exp_logits = torch.exp(logits) * logits_mask.float()
        log_prob = logits - torch.log(exp_logits.sum(-1, keepdim=True).clamp_min(_EPS))

        pos_mask_f = pos_mask.float()
        semi_mask_f = semi_pos_mask.float()
        pos_loss = -(self.temperature / self.base_temperature) * (
            (pos_mask_f * log_prob).sum(-1) / pos_mask_f.sum(-1).clamp_min(_EPS)
        )
        semi_loss = -(self.temperature / self.base_temperature) * (
            (semi_mask_f * log_prob).sum(-1) / semi_mask_f.sum(-1).clamp_min(_EPS)
        )
        return (semi_loss + pos_loss).mean() / 2.0


class SynergisticRepresentationLoss(nn.Module):
    """Stage-1 SRL wrapper with official-style L_reg and L_CL.

    Modes:
        mode="reg": compute only L_reg for slot specialization.
        mode="cl":  compute L_CL = ENCCons + DECCons, plus optional TV smoothness.
        mode="none": return zero.
    """

    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        contrast_dim: int = 256,
        reg_k: int = 5,
        temperature: float = 0.1,
        base_temperature: float = 0.07,
        topk: int = 8,
        group_frame: int = 2,
        patch_sample_size: Optional[int] = 196,
        reg_weight: float = 1.0,
        enc_cons_weight: float = 1.0,
        dec_cons_weight: float = 1.0,
        smoothness_weight: float = 0.0,
        spatial_size: Optional[Tuple[int, int]] = None,
    ):
        super().__init__()
        self.encoder_dim = int(encoder_dim)
        self.decoder_dim = int(decoder_dim)
        self.contrast_dim = int(contrast_dim)
        self.patch_sample_size = None if patch_sample_size is None else int(patch_sample_size)
        self.reg_weight = float(reg_weight)
        self.enc_cons_weight = float(enc_cons_weight)
        self.dec_cons_weight = float(dec_cons_weight)
        self.smoothness_weight = float(smoothness_weight)
        self.spatial_size = spatial_size
        self.group_frame = int(group_frame)

        self.encoder_proj = nn.Identity() if self.encoder_dim == self.contrast_dim else nn.Linear(self.encoder_dim, self.contrast_dim)
        self.decoder_proj = nn.Identity() if self.decoder_dim == self.contrast_dim else nn.Linear(self.decoder_dim, self.contrast_dim)

        self.reg_loss = SlotRedundancyLoss(k=reg_k)
        self.enc_cons = ENCConsLoss(
            temperature=temperature,
            base_temperature=base_temperature,
            topk=topk,
            group_frame=group_frame,
        )
        self.dec_cons = DECConsLoss(
            temperature=temperature,
            base_temperature=base_temperature,
            group_frame=group_frame,
        )

    def _normalize_over_slots(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp_min(_EPS)
        return x / x.sum(dim=2, keepdim=True).clamp_min(_EPS)

    def _patch_subsample(
        self,
        encoder_features: torch.Tensor,
        decoder_features: torch.Tensor,
        encoder_attn: torch.Tensor,
        decoder_masks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, N, _ = encoder_features.shape
        if self.patch_sample_size is None or self.patch_sample_size <= 0 or N <= self.patch_sample_size:
            return encoder_features, decoder_features, encoder_attn, decoder_masks
        idx = torch.randperm(N, device=encoder_features.device)[: self.patch_sample_size]
        idx = idx.sort()[0]
        return (
            encoder_features[:, :, idx, :],
            decoder_features[:, :, idx, :],
            encoder_attn[:, :, :, idx],
            decoder_masks[:, :, :, idx],
        )

    def _make_group_valid_mask(
        self,
        same_shot_pair_mask: Optional[torch.Tensor],
        B: int,
        T: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if same_shot_pair_mask is None:
            return None
        g = max(1, self.group_frame)
        T_eff = (T // g) * g
        if T_eff == 0:
            return None
        if same_shot_pair_mask.dim() == 1:
            same_shot_pair_mask = same_shot_pair_mask[None].expand(B, -1)
        same = same_shot_pair_mask.to(device=device, dtype=torch.bool)
        groups = []
        for start in range(0, T_eff, g):
            if g == 1:
                groups.append(torch.ones(B, device=device, dtype=torch.bool))
            else:
                end = min(start + g - 1, same.shape[1])
                if start >= same.shape[1] or end <= start:
                    groups.append(torch.ones(B, device=device, dtype=torch.bool))
                else:
                    groups.append(same[:, start:end].all(dim=1))
        return torch.stack(groups, dim=1) if groups else None

    def _tv_smoothness(self, encoder_attn: torch.Tensor) -> torch.Tensor:
        B, T, K, N = encoder_attn.shape
        if self.spatial_size is None:
            side = int(math.sqrt(N))
            if side * side != N:
                return _zero_like_loss(encoder_attn)
            H = W = side
        else:
            H, W = self.spatial_size
            if H * W != N:
                return _zero_like_loss(encoder_attn)
        a = encoder_attn.reshape(B * T, K, H, W)
        return (a[:, :, 1:, :] - a[:, :, :-1, :]).abs().mean() + (a[:, :, :, 1:] - a[:, :, :, :-1]).abs().mean()

    def forward(
        self,
        encoder_attn: torch.Tensor,
        decoder_masks: Optional[torch.Tensor],
        slots: torch.Tensor,
        encoder_features: Optional[torch.Tensor] = None,
        decoder_features: Optional[torch.Tensor] = None,
        same_shot_pair_mask: Optional[torch.Tensor] = None,
        mode: str = "cl",
    ) -> Dict[str, torch.Tensor]:
        device = slots.device
        total = _zero_like_loss(slots)
        out: Dict[str, torch.Tensor] = {
            "loss_reg": torch.tensor(0.0, device=device),
            "loss_enc_cons": torch.tensor(0.0, device=device),
            "loss_dec_cons": torch.tensor(0.0, device=device),
            "loss_smoothness": torch.tensor(0.0, device=device),
        }

        encoder_attn = self._normalize_over_slots(encoder_attn)

        if mode == "none":
            out["loss"] = total
            return out

        if mode == "reg":
            # Official L_reg expects per-slot patch distributions.
            loss_reg = self.reg_loss(encoder_attn, slots)
            total = total + self.reg_weight * loss_reg
            out["loss_reg"] = loss_reg
            out["loss"] = total
            return out

        if mode != "cl":
            raise ValueError(f"Unknown SRL mode: {mode}")

        if decoder_masks is None or encoder_features is None or decoder_features is None:
            out["loss"] = total
            return out

        decoder_masks = self._normalize_over_slots(decoder_masks.to(device=device, dtype=encoder_attn.dtype))
        if decoder_masks.shape != encoder_attn.shape:
            raise ValueError(f"decoder_masks shape {decoder_masks.shape} does not match encoder_attn {encoder_attn.shape}")

        enc_feat, dec_feat, enc_mask, dec_mask = self._patch_subsample(
            encoder_features, decoder_features, encoder_attn, decoder_masks
        )
        enc_feat = self.encoder_proj(enc_feat)
        dec_feat = self.decoder_proj(dec_feat)

        B, T = enc_feat.shape[:2]
        group_valid = self._make_group_valid_mask(same_shot_pair_mask, B, T, device)

        # DECCons: decoder trainable features are guided by encoder group masks.
        loss_dec = self.dec_cons(dec_feat, enc_feat, enc_mask, group_valid_mask=group_valid)
        # ENCCons: encoder trainable features are denoised using decoder masks/features.
        loss_enc = self.enc_cons(enc_feat, dec_feat, dec_mask, group_valid_mask=group_valid)
        total = total + self.dec_cons_weight * loss_dec + self.enc_cons_weight * loss_enc
        out["loss_dec_cons"] = loss_dec
        out["loss_enc_cons"] = loss_enc

        if self.smoothness_weight > 0:
            loss_smooth = self._tv_smoothness(encoder_attn)
            total = total + self.smoothness_weight * loss_smooth
            out["loss_smoothness"] = loss_smooth

        out["loss"] = total
        return out
