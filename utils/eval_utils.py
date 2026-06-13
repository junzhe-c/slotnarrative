"""
Shared evaluation utilities for slot video encoder training scripts.

Contains helper functions for converting slot attention to masks and
processing ground truth masks for FG-ARI / mBO computation.
"""

import logging
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def attention_to_masks(attention: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
    """Convert slot attention weights to segmentation masks.
    
    Args:
        attention: (B, T, K, N) slot attention weights
        image_size: (H, W) target image size
        
    Returns:
        masks: (B, T, K, H, W) one-hot segmentation masks
    """
    B, T, K, N = attention.shape
    H, W = image_size
    patch_h = patch_w = int(N ** 0.5)
    
    attention = attention.reshape(B * T, K, patch_h, patch_w)
    attention = F.interpolate(attention, size=(H, W), mode='bilinear', align_corners=False)
    
    slot_idx = attention.argmax(dim=1)
    masks = F.one_hot(slot_idx, num_classes=K).permute(0, 3, 1, 2).float()
    masks = masks.reshape(B, T, K, H, W)
    
    return masks


def process_gt_masks(gt_masks: torch.Tensor, target_shape: Tuple[int, ...]) -> Optional[torch.Tensor]:
    """Process ground truth masks to match expected format.
    
    Args:
        gt_masks: Raw ground truth masks from dataset
        target_shape: (B, T, K_pred, H, W) expected shape
        
    Returns:
        Processed masks (B, T, K_gt, H, W) or None if processing fails
    """
    B, T, K_pred, H, W = target_shape
    
    try:
        if gt_masks.dim() == 4:
            gt_h, gt_w = gt_masks.shape[-2], gt_masks.shape[-1]
            if gt_h != H or gt_w != W:
                gt_masks = F.interpolate(
                    gt_masks.float().unsqueeze(1),
                    size=(T, H, W),
                    mode='nearest',
                ).squeeze(1).long()
            
            num_classes = int(gt_masks.max().item()) + 1
            gt_masks = F.one_hot(gt_masks.long(), num_classes=num_classes)
            gt_masks = gt_masks.permute(0, 1, 4, 2, 3).float()
        
        elif gt_masks.dim() == 5:
            if gt_masks.shape[2] < gt_masks.shape[3] and gt_masks.shape[2] < gt_masks.shape[4]:
                gt_masks = gt_masks.float()
            elif gt_masks.shape[-1] < gt_masks.shape[-2]:
                gt_masks = gt_masks.permute(0, 1, 4, 2, 3).float()
            else:
                gt_masks = gt_masks.float()
            
            gt_h, gt_w = gt_masks.shape[-2], gt_masks.shape[-1]
            if gt_h != H or gt_w != W:
                B_gt, T_gt, K_gt = gt_masks.shape[:3]
                gt_masks = gt_masks.reshape(B_gt * T_gt, K_gt, gt_h, gt_w)
                gt_masks = F.interpolate(gt_masks, size=(H, W), mode='nearest')
                gt_masks = gt_masks.reshape(B_gt, T_gt, K_gt, H, W)
        else:
            return None
        
        return gt_masks
    except Exception as e:
        logging.warning(f"Failed to process gt_masks: {e}")
        return None