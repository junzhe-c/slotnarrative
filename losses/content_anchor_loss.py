"""
Content-Anchoring Loss (L_align) for SlotNarrative Stage 1.

Motivation
----------
The slot-content probe showed Stage-1 slot vectors are *channel-dominated*:
appearance is linearly decodable from a slot vector (R²≈0.47) but is invisible
to cosine geometry (same-instance-cross-slot minus random ≈ 0.04). This is a
shortcut solution of the slot-level temporal contrastive objective — a slot can
emit a near-constant, mutually-orthogonal "which slot am I" code and score
perfectly on contrast without ever encoding *what* it holds. Every downstream
identity mechanism (memory re-ID, identity prototypes) reads slot cosine, so it
is reading near-zero content.

L_align breaks the shortcut: it forces each slot vector to predict the
attention-pooled SigLIP appearance of the region that slot attends to. A pure
channel code cannot satisfy this (a constant vector cannot predict a
content-varying target), so the optimum must route appearance into the slot
vector — and, because the target is formed by the slot's OWN attention map, the
attention must also concentrate on a semantically coherent region for the
pooled target to be predictable. One loss pressures both the slot geometry and
the attention focus.

Definition
----------
    pooled_{b,t,k} = sum_n  attn_norm_{b,t,k,n} · vision_feat_{b,t,n}      (D_v)
    L_align        = mean_{visible (b,t,k)}  1 − cos( g(slot_{b,t,k}),
                                                       stopgrad(pooled_{b,t,k}) )

  - attn_norm is patch-normalized (sum_n = 1), i.e. a weighted mean over patches.
  - g is a small learned projection slot_dim → D_v (the slot need not BE the
    appearance, only linearly map to it — matching how the probe decodes it).
  - stopgrad on the target: vision features are frozen SigLIP; we only pull the
    slot toward the appearance, never the reverse.
  - masked to visible slots (p_visible > threshold); empty/occluded slots have
    no meaningful pooled target.

This is intentionally a *direction* (cosine) objective, mirroring the metric the
downstream cosine machinery uses, so improvement shows up where it matters: the
probe's B−C gap and same-instance-cross-slot similarity.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContentAnchorLoss(nn.Module):
    def __init__(
        self,
        slot_dim: int,
        vision_dim: int = 1152,
        proj_hidden: Optional[int] = None,
        num_layers: int = 2,
        visibility_threshold: float = 0.5,
        detach_target: bool = True,
    ):
        super().__init__()
        self.slot_dim = slot_dim
        self.vision_dim = vision_dim
        self.visibility_threshold = visibility_threshold
        self.detach_target = detach_target

        if proj_hidden is None:
            proj_hidden = max(slot_dim, vision_dim // 2)

        if num_layers == 1:
            self.project = nn.Linear(slot_dim, vision_dim)
        else:
            layers = [nn.Linear(slot_dim, proj_hidden), nn.GELU()]
            for _ in range(num_layers - 2):
                layers += [nn.Linear(proj_hidden, proj_hidden), nn.GELU()]
            layers.append(nn.Linear(proj_hidden, vision_dim))
            self.project = nn.Sequential(*layers)

    def forward(
        self,
        slots: torch.Tensor,                 # (B, T, K, D_s)
        attention_normalized: torch.Tensor,  # (B, T, K, N) sum_n = 1
        vision_features: torch.Tensor,       # (B, T, N, D_v) raw SigLIP
        p_visible: Optional[torch.Tensor] = None,  # (B, T, K) hard visibility, if available
        slot_mass: Optional[torch.Tensor] = None,  # (B, T, K) soft occupancy (sum_k=1 attn mass)
    ) -> Dict[str, torch.Tensor]:
        B, T, K, D_s = slots.shape
        N = attention_normalized.shape[-1]
        device = slots.device

        # Attention-pooled appearance per (b,t,k): weighted mean over patches.
        # attention_normalized already sums to 1 over N, so this is a convex
        # combination of patch features = the region's mean appearance.
        pooled = torch.einsum(
            "btkn,btnd->btkd", attention_normalized, vision_features)  # (B,T,K,D_v)
        if self.detach_target:
            pooled = pooled.detach()

        pred = self.project(slots)  # (B, T, K, D_v)

        pred_n = F.normalize(pred, dim=-1, eps=1e-8)
        targ_n = F.normalize(pooled, dim=-1, eps=1e-8)
        cos = (pred_n * targ_n).sum(dim=-1)          # (B, T, K)
        per_slot_loss = 1.0 - cos                     # (B, T, K)

        # Weighting: prefer a hard visibility mask if provided; otherwise use
        # the slot's competitive attention mass as a soft occupancy weight, so
        # empty / diffuse slots (low mass) contribute little and the pooled
        # target — meaningless for an unoccupied slot — does not dominate.
        if p_visible is not None:
            weight = (p_visible > self.visibility_threshold).to(per_slot_loss.dtype)
        elif slot_mass is not None:
            weight = slot_mass.to(per_slot_loss.dtype)
        else:
            weight = torch.ones_like(per_slot_loss)

        denom = weight.sum().clamp(min=1e-6)
        loss = (per_slot_loss * weight).sum() / denom
        align_cos = (cos * weight).sum() / denom

        return {
            "loss": loss,
            "align_cos": align_cos.detach(),
            "valid_slot_rate": ((weight > 1e-6).float().mean()).detach(),
        }