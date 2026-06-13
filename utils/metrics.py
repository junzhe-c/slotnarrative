"""
Metrics for evaluating object-centric representations.

Strictly follows the official SlotContrast implementation:
https://github.com/martius-lab/slotcontrast/blob/main/slotcontrast/metrics.py

Implements:
- VideoARI (Video-level Adjusted Rand Index)
- VideoIoU (Video-level mean Intersection over Union)
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


# =============================================================================
# Core ARI Computation (exact copy from official SlotContrast)
# =============================================================================

def adjusted_rand_index(
    true_mask: torch.Tensor,
    pred_mask: torch.Tensor,
) -> torch.Tensor:
    """Computes the adjusted Rand index (ARI), a clustering similarity score.

    Adapted to Pytorch from SAVi Jax implementation:
    https://github.com/google-research/slot-attention-video/blob/main/savi/lib/metrics.py

    Args:
        true_mask: A binary tensor of shape (batch_size, n_points, n_true_clusters). The true cluster
            assignment encoded as one-hot with missing values allowed.
        pred_mask: A binary tensor of shape (batch_size, n_points, n_pred_clusters). The predicted
            cluster assignment encoded as one-hot.

    Returns:
        ARI scores as a tensor of shape (batch_size,).
    """
    N = torch.einsum("bpc, bpk -> bck", true_mask.to(torch.float64), pred_mask.to(torch.float64))
    A = torch.sum(N, axis=-1)  # row-sum  (batch_size, c)
    B = torch.sum(N, axis=-2)  # col-sum  (batch_size, k)
    num_points = torch.sum(A, axis=1)

    rindex = torch.sum(N * (N - 1), axis=[1, 2])
    aindex = torch.sum(A * (A - 1), axis=1)
    bindex = torch.sum(B * (B - 1), axis=1)
    expected_rindex = aindex * bindex / torch.clip(num_points * (num_points - 1), min=1)
    max_rindex = (aindex + bindex) / 2
    denominator = max_rindex - expected_rindex
    ari = (rindex - expected_rindex) / denominator

    # There are two cases for which the denominator can be zero:
    # 1. If both label_pred and label_true assign all pixels to a single cluster.
    #    (max_rindex == expected_rindex == rindex == num_points * (num_points-1))
    # 2. If both label_pred and label_true assign max 1 point to each cluster.
    #    (max_rindex == expected_rindex == rindex == 0)
    # In both cases, we want the ARI score to be 1.0:
    return torch.where(denominator != 0.0, ari, 1.0)


# =============================================================================
# Core IoU Computation (exact copy from official SlotContrast)
# =============================================================================

def confusion_matrix(true_mask: torch.Tensor, pred_mask: torch.Tensor):
    """Computes confusion matrix between two sets of masks.

    Args:
        true_mask: A binary tensor of shape (batch_size, n_points, n_true_classes). The true class
            mask encoded as one-hot with missing values allowed.
        pred_mask: A binary tensor of shape (batch_size, n_points, n_pred_classes). The predicted
            class mask encoded as one-hot with missing values allowed.

    Returns:
        Tuple containing the pairwise true positives (intersection), false positives and false
        negatives, all of shape (batch_size, n_true_classes, n_pred_classes).
    """
    true_mask = true_mask.to(torch.float64)
    pred_mask = pred_mask.to(torch.float64)

    true_positives = torch.einsum("bpc, bpk -> bck", true_mask, pred_mask)  # B x C x K
    n_true_points = true_mask.sum(1)  # B x C
    n_pred_points = pred_mask.sum(1)  # B x K

    false_positives = n_pred_points.unsqueeze(1) - true_positives  # B x C x K
    false_negatives = n_true_points.unsqueeze(2) - true_positives  # B x C x K

    return true_positives, false_positives, false_negatives


def intersection_over_union(
    true_mask: torch.Tensor,
    pred_mask: torch.Tensor,
    empty_value: float = 0.0,
):
    """Compute pairwise intersection-over-union between predicted and ground truth masks.

    Args:
        true_mask: A binary tensor of shape (batch_size, n_points, n_true_classes). The true class
            mask encoded as one-hot with missing values allowed.
        pred_mask: A binary tensor of shape (batch_size, n_points, n_pred_classes). The predicted
            class mask encoded as one-hot with missing values allowed.
        empty_value: Value to assume for the case when a class does not occur in the ground truth,
            and was also not predicted.

    Returns:
        Pairwise IoU scores as a tensor of shape (batch_size, n_true_classes, n_pred_classes).
    """
    intersection, fp, fn = confusion_matrix(true_mask, pred_mask)  # all B x C x K
    union = intersection + fp + fn
    ious = intersection / union

    # Deal with NaN from divide-by-zero (class does not occur and was not predicted)
    ious[union == 0] = empty_value

    return ious


def intersection_over_union_with_matching(
    true_mask: torch.Tensor,
    pred_mask: torch.Tensor,
    matching: str = "none",
    empty_value: float = 0.0,
) -> torch.Tensor:
    """Computes mask intersection-over-union, matching predicted masks to ground truth masks.

    Args:
        true_mask: A binary tensor of shape (batch_size, n_points, n_true_classes). The true class
            mask encoded as one-hot with missing values allowed.
        pred_mask: A binary tensor of shape (batch_size, n_points, n_pred_classes). The predicted
            class mask encoded as one-hot with missing values allowed.
        matching: How to match true classes to predicted classes. For "none", assume classes are
            ordered, i.e. the true class at index i corresponds to the predicted class at index i.
            For "overlap", match the predicted class with the highest IoU to each true class.
        empty_value: Value to assume for the case when a class does not occur in the ground truth,
            and was also not predicted.

    Returns:
        IoU scores as a tensor of shape (batch_size, n_true_classes).
    """
    assert matching in ("none", "overlap", "hungarian")

    pairwise_ious = intersection_over_union(true_mask, pred_mask, empty_value)

    if matching == "none":
        if pairwise_ious.shape[1] != pairwise_ious.shape[2]:
            raise ValueError(
                "For matching 'none', n_true_classes needs to equal n_pred_classes, but is "
                f"{pairwise_ious.shape[1]} vs {pairwise_ious.shape[2]}"
            )
        ious = torch.diagonal(pairwise_ious, dim1=-2, dim2=-1)
    elif matching == "overlap":
        ious = torch.max(pairwise_ious, dim=2).values
    elif matching == "hungarian":
        all_true_idxs, all_pred_idxs = hungarian_matching(pairwise_ious, maximize=True)
        ious = torch.zeros(
            true_mask.shape[0], true_mask.shape[2], dtype=torch.float64, device=pairwise_ious.device
        )
        for idx, (true_idxs, pred_idxs) in enumerate(zip(all_true_idxs, all_pred_idxs)):
            ious[idx, true_idxs] = pairwise_ious[idx, true_idxs, pred_idxs]
    else:
        raise ValueError(f"Unknown matching for IoU `{matching}`")

    assert ious.shape == (true_mask.shape[0], true_mask.shape[2])
    return ious


def hungarian_matching(
    cost_matrix: torch.Tensor, maximize: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bipartite graph matching using Hungarian method.

    Args:
        cost_matrix: Tensor of shape (batch_size, n_rows, n_cols) containing costs.
        maximize: If True, maximize the cost; otherwise minimize.

    Returns:
        Tuple of tensors with matched row and column indices.
    """
    import numpy as np
    import scipy.optimize

    cost_matrix_cpu = cost_matrix.detach().cpu()

    rows, cols = [], []
    for elem in cost_matrix_cpu:
        row_idxs, col_idxs = scipy.optimize.linear_sum_assignment(elem, maximize=maximize)
        rows.append(row_idxs)
        cols.append(col_idxs)

    row_idxs = torch.as_tensor(np.array(rows), dtype=torch.int64, device=cost_matrix.device)
    col_idxs = torch.as_tensor(np.array(cols), dtype=torch.int64, device=cost_matrix.device)

    return row_idxs, col_idxs


# =============================================================================
# VideoARI Metric Class (follows official implementation exactly)
# =============================================================================

class VideoARI:
    """Video-level Adjusted Rand Index metric.
    
    Computes ARI across entire video (flattening time into spatial dimension).
    Strictly follows official SlotContrast VideoARI implementation.
    
    Input format: (B, T, C, H, W) where C is the class/slot dimension.
    
    Args:
        ignore_background: If True, remove first channel (background) from GT masks.
        ignore_overlaps: If True, zero out pixels with overlapping GT classes.
    """
    
    def __init__(
        self,
        ignore_background: bool = False,
        ignore_overlaps: bool = False,
    ):
        self.ignore_background = ignore_background
        self.ignore_overlaps = ignore_overlaps
        self.reset()
    
    def reset(self):
        self.values = 0.0
        self.total = 0
    
    def update(
        self,
        true_mask: torch.Tensor,
        pred_mask: torch.Tensor,
    ):
        """Update metric.
        
        Args:
            true_mask: (B, T, C_true, H, W) binary ground truth masks
            pred_mask: (B, T, C_pred, H, W) one-hot predicted masks
        """
        # Shape validation
        assert true_mask.ndim == 5, f"Expected 5D tensor, got {true_mask.ndim}D"
        assert pred_mask.ndim == 5, f"Expected 5D tensor, got {pred_mask.ndim}D"
        
        b, t, _, h, w = true_mask.shape
        assert pred_mask.shape[0] == b and pred_mask.shape[1] == t
        assert pred_mask.shape[3] == h and pred_mask.shape[4] == w
        
        # Rearrange: (B, T, C, H, W) -> (B, T*H*W, C)
        # This is equivalent to einops "b t c h w -> b (t h w) c"
        true_mask = true_mask.permute(0, 1, 3, 4, 2).reshape(b, t * h * w, -1)
        pred_mask = pred_mask.permute(0, 1, 3, 4, 2).reshape(b, t * h * w, -1)
        
        # Convert to float
        true_mask = true_mask.float()
        pred_mask = pred_mask.float()
        
        # Validation (same as official)
        if torch.any((true_mask != 0.0) & (true_mask != 1.0)):
            raise ValueError("`true_mask` is not binary")
        if torch.any((pred_mask != 0.0) & (pred_mask != 1.0)):
            raise ValueError("`pred_mask` is not binary")
        if torch.any(pred_mask.sum(dim=-1) != 1.0):
            raise ValueError("`pred_mask` is not one-hot")
        
        n_true_classes_per_point = true_mask.sum(dim=-1)
        if not self.ignore_overlaps and torch.any(n_true_classes_per_point > 1.0):
            raise ValueError("There are overlaps in `true_mask`.")
        if self.ignore_background and torch.any(n_true_classes_per_point != 1.0):
            raise ValueError("`true_mask` is not one-hot")
        
        if self.ignore_overlaps:
            overlaps = n_true_classes_per_point > 1.0
            true_mask = true_mask.clone()
            true_mask[overlaps] = 0.0  # ARI ignores pixels where all ground truth clusters are zero
        
        if self.ignore_background:
            true_mask = true_mask[..., 1:]  # Remove the background mask
        
        values = adjusted_rand_index(true_mask, pred_mask)
        
        # Special case: skip samples without any ground truth mask
        non_empty = n_true_classes_per_point.sum(dim=-1) > 0
        values = values[non_empty]
        
        # 转换到CPU并累加（避免设备不匹配）
        self.values += values.sum().cpu().item()
        self.total += len(values)
    
    def compute(self) -> torch.Tensor:
        if self.total == 0:
            return torch.tensor(float('nan'), dtype=torch.float64)
        return torch.tensor(self.values / self.total, dtype=torch.float64)


# =============================================================================
# VideoIoU Metric Class (follows official implementation exactly)
# =============================================================================

class VideoIoU:
    """Video-level mean IoU (mBO) metric.
    
    Computes IoU across entire video with configurable matching strategy.
    Strictly follows official SlotContrast VideoIoU implementation.
    
    Input format: (B, T, C, H, W) where C is the class/slot dimension.
    
    Args:
        ignore_background: If True, remove first channel (background) from GT masks.
        ignore_overlaps: If True, zero out pixels with overlapping GT classes.
        matching: Matching strategy ('none', 'overlap', or 'hungarian').
    """
    
    def __init__(
        self,
        ignore_background: bool = False,
        ignore_overlaps: bool = False,
        matching: str = "none",
    ):
        self.ignore_background = ignore_background
        self.ignore_overlaps = ignore_overlaps
        self.matching = matching
        if matching not in ("none", "overlap", "hungarian"):
            raise ValueError("`matching` needs to be 'none' or 'overlap' or 'hungarian'")
        self.reset()
    
    def reset(self):
        self.values = 0.0
        self.total = 0
    
    def update(
        self,
        true_mask: torch.Tensor,
        pred_mask: torch.Tensor,
    ):
        """Update metric.
        
        Args:
            true_mask: (B, T, C_true, H, W) binary ground truth masks
            pred_mask: (B, T, C_pred, H, W) one-hot predicted masks
        """
        # Shape validation
        assert true_mask.ndim == 5, f"Expected 5D tensor, got {true_mask.ndim}D"
        assert pred_mask.ndim == 5, f"Expected 5D tensor, got {pred_mask.ndim}D"
        
        b, t, _, h, w = true_mask.shape
        assert pred_mask.shape[0] == b and pred_mask.shape[1] == t
        assert pred_mask.shape[3] == h and pred_mask.shape[4] == w
        
        # Rearrange: (B, T, C, H, W) -> (B, T*H*W, C)
        true_mask = true_mask.permute(0, 1, 3, 4, 2).reshape(b, t * h * w, -1)
        pred_mask = pred_mask.permute(0, 1, 3, 4, 2).reshape(b, t * h * w, -1)
        
        # Convert to float
        true_mask = true_mask.float()
        pred_mask = pred_mask.float()
        
        # Validation (same as official)
        if torch.any((true_mask != 0.0) & (true_mask != 1.0)):
            raise ValueError("`true_mask` is not binary")
        if torch.any((pred_mask != 0.0) & (pred_mask != 1.0)):
            raise ValueError("`pred_mask` is not binary")
        if torch.any(pred_mask.sum(dim=-1) != 1.0):
            raise ValueError("`pred_mask` is not one-hot")
        
        n_true_classes_per_point = true_mask.sum(dim=-1)
        if not self.ignore_overlaps and torch.any(n_true_classes_per_point > 1.0):
            raise ValueError("There are overlaps in `true_mask`.")
        if self.ignore_background and torch.any(n_true_classes_per_point != 1.0):
            raise ValueError("`true_mask` is not one-hot")
        
        if self.ignore_overlaps:
            overlaps = n_true_classes_per_point > 1.0
            true_mask = true_mask.clone()
            true_mask[overlaps] = 0.0
            pred_mask = pred_mask.clone()
            pred_mask[overlaps] = 0.0
        
        if self.ignore_background:
            true_mask = true_mask[..., 1:]  # Remove the background mask
        
        values = intersection_over_union_with_matching(
            true_mask, pred_mask, self.matching, empty_value=0.0
        )
        active_true_classes = true_mask.sum(dim=1) > 0
        
        # Compute mean IoU, ignoring empty true classes. This assumes that true-pred class pairs
        # with union==0 have been assigned zero IoU.
        n_true_classes = active_true_classes.sum(dim=-1)
        mean_iou = values.sum(dim=-1) / n_true_classes
        
        # Special case: skip samples without any ground truth mask
        non_empty = n_true_classes > 0
        mean_iou = mean_iou[non_empty]
        
        # 转换到CPU并累加（避免设备不匹配）
        self.values += mean_iou.sum().cpu().item()
        self.total += len(mean_iou)
    
    def compute(self) -> torch.Tensor:
        if self.total == 0:
            return torch.tensor(float('nan'), dtype=torch.float64)
        return torch.tensor(self.values / self.total, dtype=torch.float64)


# =============================================================================
# Utility Functions
# =============================================================================

def masks_to_one_hot(masks: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Convert integer mask to one-hot encoding.
    
    Args:
        masks: (B, T, H, W) integer masks with values in [0, num_classes)
        num_classes: Number of classes
    
    Returns:
        (B, T, num_classes, H, W) one-hot masks
    """
    B, T, H, W = masks.shape
    one_hot = F.one_hot(masks.long(), num_classes=num_classes)  # (B, T, H, W, C)
    return one_hot.permute(0, 1, 4, 2, 3).float()  # (B, T, C, H, W)


def attention_to_masks(
    attention: torch.Tensor,
    image_size: Tuple[int, int],
) -> torch.Tensor:
    """Convert slot attention weights to one-hot segmentation masks.
    
    Args:
        attention: (B, K, N) or (B, T, K, N) attention weights
        image_size: (H, W) target image size
    
    Returns:
        masks: (B, K, H, W) or (B, T, K, H, W) one-hot masks
    """
    has_time = attention.dim() == 4
    
    if has_time:
        B, T, K, N = attention.shape
        attention = attention.reshape(B * T, K, N)
    else:
        B, K, N = attention.shape
        T = None
    
    # Infer patch grid size
    patch_h = patch_w = int(N ** 0.5)
    assert patch_h * patch_w == N, f"Cannot infer patch grid from N={N}"
    
    # Reshape to spatial
    attention = attention.reshape(-1, K, patch_h, patch_w)
    
    # Upsample
    H, W = image_size
    attention = F.interpolate(attention, size=(H, W), mode='bilinear', align_corners=False)
    
    # Hard assignment via argmax
    slot_idx = attention.argmax(dim=1)  # (B*T, H, W) or (B, H, W)
    
    # One-hot encode
    masks = F.one_hot(slot_idx, num_classes=K)  # (..., H, W, K)
    masks = masks.permute(0, 3, 1, 2).float()  # (..., K, H, W)
    
    if has_time:
        masks = masks.reshape(B, T, K, H, W)
    
    return masks


# =============================================================================
# Combined Metrics Helper
# =============================================================================

class SlotSegmentationMetrics:
    """Combined metrics for slot-based video segmentation.
    
    Uses VideoARI and VideoIoU with official SlotContrast settings.
    
    Default settings match the official evaluation:
    - ignore_background=True (FG-ARI)
    - ignore_overlaps=True
    - matching='overlap' for IoU
    """
    
    def __init__(
        self,
        ignore_background: bool = True,
        ignore_overlaps: bool = True,
    ):
        self.video_ari = VideoARI(
            ignore_background=ignore_background,
            ignore_overlaps=ignore_overlaps,
        )
        self.video_iou = VideoIoU(
            ignore_background=ignore_background,
            ignore_overlaps=ignore_overlaps,
            matching='overlap',
        )
    
    def reset(self):
        self.video_ari.reset()
        self.video_iou.reset()
    
    def update(
        self,
        true_mask: torch.Tensor,
        pred_mask: torch.Tensor,
    ):
        """
        Args:
            true_mask: (B, T, C, H, W) binary ground truth masks
            pred_mask: (B, T, C, H, W) one-hot predicted masks
        """
        self.video_ari.update(true_mask, pred_mask)
        self.video_iou.update(true_mask, pred_mask)
    
    def compute(self) -> Dict[str, torch.Tensor]:
        return {
            'video_ari': self.video_ari.compute(),
            'video_mbo': self.video_iou.compute(),
        }
