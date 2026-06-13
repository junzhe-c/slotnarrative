"""
Stage 2 anti-collapse losses for SlotNarrative.

These address the diagnosed Stage 2 failure mode where the trajectory encoder
collapses to a near-constant output (state cos ≈ 0.99 across time, vs ≈ 0.85
for random init).

1. ``state_temporal_decorr_loss``: hinge penalty on cos(state_t, state_{t+1})
   exceeding ``margin``. Penalizes degenerate constant outputs.

2. ``state_obs_contrastive_loss``: per-(batch, slot) temporal InfoNCE
   between states and observations. Forces states to carry time-specific
   information by making state_t closest to obs_t among all obs_{t'}.

NOTE on Stage 1: Stage 1 uses the existing ``losses/slot_contrast.py``
(Manasyan SlotContrast, the official implementation already in this repo)
combined with ``losses/reconstruction_loss.py`` (DINOSAUR-style feature
reconstruction). No new Stage 1 loss lives here.

All losses are DDP-safe and bf16-safe (no fp32-only ops, no host syncs).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def state_temporal_decorr_loss(
    states: torch.Tensor,
    margin: float = 0.95,
) -> torch.Tensor:
    """Hinge penalty on cos(state_t, state_{t+1}) > margin.

    Args:
        states: (B, T, K, D). T must be >= 2.
        margin: cosine threshold above which we penalize. Healthy dynamics
            (cos ≈ 0.7–0.9) lie under the margin and incur zero loss.

    Returns:
        Scalar loss = mean(relu(cos - margin)^2).
    """
    if states.dim() != 4:
        raise ValueError(f"expected (B, T, K, D); got {tuple(states.shape)}")
    if states.shape[1] < 2:
        return states.new_zeros(())

    s = F.normalize(states, dim=-1)
    cos = (s[:, :-1] * s[:, 1:]).sum(dim=-1)  # (B, T-1, K)
    penalty = F.relu(cos - margin) ** 2
    return penalty.mean()


def state_obs_contrastive_loss(
    states: torch.Tensor,
    observations: torch.Tensor,
    obs_proj: Optional[nn.Module] = None,
    temperature: float = 0.1,
    symmetric: bool = True,
) -> torch.Tensor:
    """Per-(batch, slot) temporal InfoNCE between states and observations.

    For each (b, k) and time t, the positive is observation (b, k, t);
    negatives are observations (b, k, t') for t' != t.

    Args:
        states:       (B, T, K, D_state).
        observations: (B, T, K, D_obs). When D_obs != D_state, ``obs_proj``
                      must map obs -> D_state. The caller owns ``obs_proj``
                      so it participates in DDP sync and optimizer state.
        temperature:  InfoNCE temperature.
        symmetric:    average state->obs and obs->state directions.

    Returns:
        Scalar loss. Chance level ≈ ln(T).
    """
    if states.dim() != 4 or observations.dim() != 4:
        raise ValueError(
            f"expected (B, T, K, D); got states {tuple(states.shape)}, "
            f"obs {tuple(observations.shape)}"
        )
    if states.shape[:3] != observations.shape[:3]:
        raise ValueError(
            f"BTK must match: states {tuple(states.shape)}, obs {tuple(observations.shape)}"
        )
    B, T, K, _ = states.shape
    if T < 2:
        return states.new_zeros(())

    if states.shape[-1] != observations.shape[-1]:
        if obs_proj is None:
            raise ValueError(
                f"D_state={states.shape[-1]} != D_obs={observations.shape[-1]}; "
                f"pass obs_proj to align dims."
            )
        observations = obs_proj(observations)

    # (B*K, T, D)
    s = F.normalize(states.permute(0, 2, 1, 3).reshape(B * K, T, -1), dim=-1)
    o = F.normalize(observations.permute(0, 2, 1, 3).reshape(B * K, T, -1), dim=-1)

    sims = torch.bmm(s, o.transpose(1, 2)) / temperature  # (B*K, T, T)
    labels = torch.arange(T, device=states.device).unsqueeze(0).expand(B * K, -1)

    loss = F.cross_entropy(sims.reshape(B * K * T, T), labels.reshape(B * K * T))
    if symmetric:
        sims_rev = sims.transpose(1, 2)
        loss = 0.5 * (
            loss + F.cross_entropy(sims_rev.reshape(B * K * T, T), labels.reshape(B * K * T))
        )
    return loss


# =============================================================================
# Sanity test
# =============================================================================
if __name__ == "__main__":
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B, T, K = 4, 5, 11
    D_state, D_obs = 64, 25

    states = torch.randn(B, T, K, D_state, device=device, requires_grad=True)
    l_dec = state_temporal_decorr_loss(states, margin=0.95)
    l_dec.backward(retain_graph=True)
    print(f"[OK] state_temporal_decorr (random) = {l_dec.item():.6f}  "
          f"(should be ~0; random vectors rarely cos>0.95)")

    s_collapse = torch.ones(B, T, K, D_state, device=device) + \
                 1e-3 * torch.randn(B, T, K, D_state, device=device)
    s_collapse.requires_grad_(True)
    l_dec2 = state_temporal_decorr_loss(s_collapse, margin=0.95)
    print(f"[OK] state_temporal_decorr (collapsed) = {l_dec2.item():.6f}  "
          f"(should be MUCH > random case — sanity: penalty fires)")

    obs = torch.randn(B, T, K, D_obs, device=device)
    proj = nn.Linear(D_obs, D_state).to(device)
    l_obs = state_obs_contrastive_loss(states, obs, obs_proj=proj, temperature=0.1)
    l_obs.backward()
    chance = torch.log(torch.tensor(float(T))).item()
    print(f"[OK] state_obs_contrastive = {l_obs.item():.4f}  (chance ~ ln(T) = {chance:.4f})")