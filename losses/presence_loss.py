"""
Presence Estimation Loss for SlotNarrative Stage 1.

Tier 1 (Strong Supervision): Uses GT segmentation masks from MOVi to supervise
presence estimation. GT objects are matched to predicted slots via soft attention
overlap (more stable than Hungarian matching when slot cosine ≈ 0.999).

GT label construction:
    p_exist_gt[t, obj] = 1 if any pixel of obj is present in frame t
    p_visible_gt[t, obj] = 1 if obj occupies > min_area pixels in frame t

Matching: Soft overlap between attention maps and GT masks. Each GT object
is assigned to the slot with maximum attention-mask overlap, using greedy
assignment with conflict resolution (highest overlap wins).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


def compute_gt_presence_labels(
    segmentations: torch.Tensor,
    min_area_ratio: float = 0.001,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute ground truth presence labels from segmentation masks.
    
    Args:
        segmentations: (B, T, num_classes, H, W) one-hot GT masks (bool)
            num_classes includes background at index 0
        min_area_ratio: minimum area ratio to count as "visible"
        
    Returns:
        gt_exist: (B, T, num_fg_objects) binary, 1 if object has any pixel
        gt_visible: (B, T, num_fg_objects) binary, 1 if object > min_area
        gt_masks_flat: (B, T, num_fg_objects, H*W) flattened foreground masks
    """
    B, T, C, H, W = segmentations.shape
    total_pixels = H * W
    min_area = max(1, int(min_area_ratio * total_pixels))
    
    # Remove background (index 0), keep foreground objects
    fg_masks = segmentations[:, :, 1:, :, :]  # (B, T, num_fg, H, W)
    num_fg = fg_masks.shape[2]
    
    # Flatten spatial dims
    fg_masks_flat = fg_masks.reshape(B, T, num_fg, -1).float()  # (B, T, num_fg, H*W)
    
    # Object pixel count per frame
    pixel_counts = fg_masks_flat.sum(dim=-1)  # (B, T, num_fg)
    
    # GT labels
    gt_exist = (pixel_counts > 0).float()            # (B, T, num_fg)
    gt_visible = (pixel_counts > min_area).float()    # (B, T, num_fg)
    
    return gt_exist, gt_visible, fg_masks_flat


def match_slots_to_gt(
    attention: torch.Tensor,
    gt_masks_flat: torch.Tensor,
    spatial_size: int,
) -> torch.Tensor:
    """
    Match predicted slots to GT objects using soft attention overlap.
    
    Instead of Hungarian matching on binarized IoU (unstable when attention
    is diffuse or slot cosine similarity ≈ 0.999), we use direct soft overlap
    between continuous attention maps and GT masks.
    
    For each GT object j, find the slot k whose attention overlaps most with
    GT mask j:
        overlap[k, j] = Σ_n A_{k,n} · M_{j,n}
    Normalized by GT mask area so overlap ∈ [0, 1].
    
    Assignment is greedy with conflict resolution: if two GT objects want the
    same slot, the one with higher overlap wins; the other gets the next best.
    
    Advantages over Hungarian on binary IoU:
    - No binarization threshold needed (removes a fragile hyperparameter)
    - Soft attention values give smoother, more stable overlap scores
    - Works even when attention is diffuse (background slots get low overlap)
    - O(K·num_fg) per sample, no scipy dependency for matching
    
    Args:
        attention: (B, T, K, N) slot attention maps
        gt_masks_flat: (B, T, num_fg, H*W) flattened GT foreground masks
        spatial_size: H = W of attention spatial grid
        
    Returns:
        assignment: (B, num_fg) indices into slot dimension
            assignment[b, j] = k means GT object j is matched to slot k
            -1 if no valid match
    """
    B, T, K, N = attention.shape
    num_fg = gt_masks_flat.shape[2]
    H_gt = int(gt_masks_flat.shape[-1] ** 0.5)
    
    device = attention.device
    assignment = torch.full((B, num_fg), -1, dtype=torch.long, device=device)
    
    for b in range(B):
        # Time-averaged attention for stable matching
        attn_avg = attention[b].mean(dim=0)  # (K, N)
        
        # Time-averaged GT masks
        gt_avg = gt_masks_flat[b].mean(dim=0)  # (num_fg, H_gt*W_gt)
        
        # Resize GT masks to attention resolution if needed
        if H_gt != spatial_size:
            gt_2d = gt_avg.reshape(num_fg, H_gt, H_gt)
            gt_resized = F.interpolate(
                gt_2d.unsqueeze(1).float(),
                size=(spatial_size, spatial_size),
                mode='bilinear', align_corners=False,
            ).squeeze(1)  # (num_fg, spatial_size, spatial_size)
            gt_flat = gt_resized.reshape(num_fg, -1)  # (num_fg, N)
        else:
            gt_flat = gt_avg  # (num_fg, N)
        
        # Filter out GT objects with zero area
        gt_area = gt_flat.sum(dim=-1)  # (num_fg,)
        valid_gt = gt_area > 0  # (num_fg,)
        
        if valid_gt.sum() == 0:
            continue
        
        # Soft overlap: Σ_n A_{k,n} · M_{j,n}, normalized by GT area
        # overlap[k, j] = how much of GT object j's support is covered by slot k
        overlap = torch.mm(attn_avg, gt_flat.t())  # (K, num_fg)
        overlap_norm = overlap / gt_area.unsqueeze(0).clamp(min=1e-8)  # (K, num_fg)
        
        # Greedy assignment with conflict resolution
        # Process GT objects in descending order of their best overlap
        # (most confident matches first)
        best_overlap_per_gt = overlap_norm.max(dim=0).values  # (num_fg,)
        
        used_slots = set()
        # Sort GT objects by their best overlap (descending = most confident first)
        gt_order = best_overlap_per_gt.argsort(descending=True)
        
        for j_idx in gt_order:
            j = j_idx.item()
            if not valid_gt[j]:
                continue
            
            # Find best available slot for this GT object
            slot_scores = overlap_norm[:, j].clone()  # (K,)
            # Mask out already-used slots
            for used_k in used_slots:
                slot_scores[used_k] = -1
            
            best_k = slot_scores.argmax().item()
            
            if slot_scores[best_k] > 0:  # only assign if positive overlap
                assignment[b, j] = best_k
                used_slots.add(best_k)
    
    return assignment


class PresenceLoss(nn.Module):
    """
    Presence estimation loss for Stage 1 (Tier 1: Strong Supervision).
    
    Uses GT segmentation masks from MOVi to supervise p_exist and p_visible.
    
    Args:
        min_area_ratio: minimum area ratio for "visible" label
        exist_weight: weight for existence BCE loss
        visible_weight: weight for visibility BCE loss  
        label_smoothing: label smoothing for BCE (0 = no smoothing)
        unmatched_weight: loss weight for unmatched slots (exist=0 supervision).
            Matched slots get weight=1.0, unmatched get this value.
            Set to 0.0 to completely ignore unmatched slots.
    """
    
    def __init__(
        self,
        min_area_ratio: float = 0.001,
        exist_weight: float = 1.0,
        visible_weight: float = 1.0,
        label_smoothing: float = 0.0,
        unmatched_weight: float = 0.3,
    ):
        super().__init__()
        self.min_area_ratio = min_area_ratio
        self.exist_weight = exist_weight
        self.visible_weight = visible_weight
        self.label_smoothing = label_smoothing
        self.unmatched_weight = unmatched_weight
    
    def forward(
        self,
        logits_exist: torch.Tensor,
        logits_visible: torch.Tensor,
        attention: torch.Tensor,
        segmentations: torch.Tensor,
        spatial_size: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute presence loss.
        
        Args:
            logits_exist: (B, T, K) raw logits for existence prediction
            logits_visible: (B, T, K) raw logits for visibility prediction
            attention: (B, T, K, N) slot attention maps
            segmentations: (B, T, num_classes, H, W) one-hot GT masks
            spatial_size: attention spatial resolution
            
        Returns:
            Dict with:
                - 'loss': total presence loss
                - 'loss_exist': existence BCE loss
                - 'loss_visible': visibility BCE loss
                - 'exist_f1': F1 score for existence prediction
                - 'visible_f1': F1 score for visibility prediction
        """
        B, T, K = logits_exist.shape
        device = logits_exist.device
        
        # Step 1: Compute GT labels
        gt_exist, gt_visible, gt_masks_flat = compute_gt_presence_labels(
            segmentations, self.min_area_ratio
        )
        num_fg = gt_exist.shape[2]
        
        # Step 2: Match slots to GT objects
        assignment = match_slots_to_gt(
            attention, gt_masks_flat, spatial_size
        )  # (B, num_fg)
        
        # Step 3: Build per-slot labels using assignment
        # Matched slots: use GT labels, loss weight = 1.0
        # Unmatched slots: label = exist=0, loss weight = unmatched_weight
        # This ensures model learns to output exist=0 for empty slots,
        # while reducing gradient noise from unstable matching.
        slot_exist_labels = torch.zeros(B, T, K, device=device)
        slot_visible_labels = torch.zeros(B, T, K, device=device)
        slot_mask = torch.zeros(B, T, K, device=device)  # 1 = matched
        
        for b in range(B):
            for j in range(num_fg):
                k = assignment[b, j].item()
                if k >= 0 and k < K:
                    slot_exist_labels[b, :, k] = gt_exist[b, :, j]
                    slot_visible_labels[b, :, k] = gt_visible[b, :, j]
                    slot_mask[b, :, k] = 1.0
        
        # Build loss weight: matched=1.0, unmatched=unmatched_weight
        loss_weight = slot_mask + (1.0 - slot_mask) * self.unmatched_weight
        
        # Save binary labels BEFORE smoothing — used for F1 computation
        slot_exist_labels_binary = slot_exist_labels.clone()
        slot_visible_labels_binary = slot_visible_labels.clone()
        
        # Step 4: Apply label smoothing (only for loss, not for F1)
        if self.label_smoothing > 0:
            eps = self.label_smoothing
            slot_exist_labels = slot_exist_labels * (1 - eps) + 0.5 * eps
            slot_visible_labels = slot_visible_labels * (1 - eps) + 0.5 * eps
        
        # Step 5: Compute BCE loss with asymmetric weighting
        if loss_weight.sum() > 0:
            loss_exist = F.binary_cross_entropy_with_logits(
                logits_exist, slot_exist_labels, weight=loss_weight, reduction='sum'
            ) / (loss_weight.sum() + 1e-8)
        else:
            loss_exist = torch.tensor(0.0, device=device, requires_grad=True)
        
        # For visibility: only compute on matched + existing objects
        visible_mask = slot_mask * slot_exist_labels_binary
        if visible_mask.sum() > 0:
            loss_visible = F.binary_cross_entropy_with_logits(
                logits_visible, slot_visible_labels,
                weight=visible_mask, reduction='sum'
            ) / (visible_mask.sum() + 1e-8)
        else:
            loss_visible = torch.tensor(0.0, device=device, requires_grad=True)
        
        total_loss = self.exist_weight * loss_exist + self.visible_weight * loss_visible
        
        # Step 6: Compute F1 on ALL slots using BINARY labels
        # (at inference time we don't know which slots are matched,
        #  so F1 must reflect the full-slot prediction scenario)
        with torch.no_grad():
            all_mask = torch.ones(B, T, K, device=device)
            pred_exist = (logits_exist > 0).float()
            
            # F1 for existence — on all slots
            tp = (pred_exist * slot_exist_labels_binary * all_mask).sum()
            fp = (pred_exist * (1 - slot_exist_labels_binary) * all_mask).sum()
            fn = ((1 - pred_exist) * slot_exist_labels_binary * all_mask).sum()
            
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            exist_f1 = 2 * precision * recall / (precision + recall + 1e-8)
            
            # F1 for visibility (on matched + existing objects only)
            if visible_mask.sum() > 0:
                pred_visible = (logits_visible > 0).float()
                tp_v = (pred_visible * slot_visible_labels_binary * visible_mask).sum()
                fp_v = (pred_visible * (1 - slot_visible_labels_binary) * visible_mask).sum()
                fn_v = ((1 - pred_visible) * slot_visible_labels_binary * visible_mask).sum()
                
                prec_v = tp_v / (tp_v + fp_v + 1e-8)
                rec_v = tp_v / (tp_v + fn_v + 1e-8)
                visible_f1 = 2 * prec_v * rec_v / (prec_v + rec_v + 1e-8)
            else:
                visible_f1 = torch.tensor(0.0, device=device)
        
        return {
            'loss': total_loss,
            'loss_exist': loss_exist.detach(),
            'loss_visible': loss_visible.detach(),
            'exist_f1': exist_f1,
            'visible_f1': visible_f1,
        }