"""
Transform builders for video and image data.
"""

from functools import partial
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from torchvision import transforms as tvt

from . import transforms_video

# Normalization constants
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

MOVI_MEAN = [0.5, 0.5, 0.5]
MOVI_STD = [0.5, 0.5, 0.5]

# SigLIP uses same as MOVI
SIGLIP_MEAN = [0.5, 0.5, 0.5]
SIGLIP_STD = [0.5, 0.5, 0.5]


def build(config) -> Dict[str, tvt.Compose]:
    """Build transforms from config."""
    dataset = config.get("dataset", "movi")
    split = config.get("split", "train")
    input_size = _to_2tuple(config.get("input_size", 224))
    normalize_type = config.get("normalize_type", "siglip")
    crop_type = config.get("crop_type", "central")
    h_flip_prob = config.get("h_flip_prob", 0.5) if split == "train" else None
    
    # Select normalization
    if normalize_type == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif normalize_type in ("movi", "siglip"):
        mean, std = SIGLIP_MEAN, SIGLIP_STD
    else:
        mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
    
    # Build video transform
    video_transforms = [
        ToTensorInput(),
    ]
    
    # Add crop/resize
    if crop_type == "central":
        video_transforms.append(transforms_video.CenterFullCropVideo())
        video_transforms.append(transforms_video.ResizeVideo(input_size, mode="bilinear"))
    elif crop_type == "random" and split == "train":
        video_transforms.append(
            transforms_video.RandomResizedCropVideo(
                size=input_size,
                scale=(0.5, 1.0),
                ratio=(0.75, 1.33),
            )
        )
    else:
        video_transforms.append(transforms_video.ResizeVideo(input_size, mode="bilinear"))
    
    # Normalize
    video_transforms.append(transforms_video.NormalizeVideo(mean=mean, std=std))
    
    # Random flip for training
    if h_flip_prob is not None and split == "train":
        video_transforms.append(transforms_video.RandomHorizontalFlipVideo(p=h_flip_prob))
    
    # Convert from CFHW to FCHW
    video_transforms.append(CFHWToFCHW())
    
    transforms = {
        "video": tvt.Compose(video_transforms)
    }
    
    # Add segmentation transform if num_classes is specified
    # (for validation metrics and/or Stage 1 presence supervision)
    if config.get("num_classes"):
        num_classes = config.get("num_classes")
        seg_transforms = [
            ToTensorMask(),
            DenseToOneHotMask(num_classes=num_classes),
            MaskResize(input_size),
        ]
        transforms["segmentations"] = tvt.Compose(seg_transforms)
    
    return transforms


def _to_2tuple(val) -> Tuple[int, int]:
    if val is None:
        return None
    elif isinstance(val, int):
        return (val, val)
    else:
        return tuple(val)


class ToTensorInput:
    """Convert numpy video to float tensor."""
    
    def __call__(self, array: np.ndarray) -> torch.Tensor:
        """
        Args:
            array: (F, H, W, C) uint8
        Returns:
            tensor: (C, F, H, W) float32 in [0, 1]
        """
        tensor = torch.from_numpy(array)
        if tensor.dtype == torch.uint8:
            tensor = tensor.float() / 255.0
        # F H W C -> C F H W
        tensor = tensor.permute(3, 0, 1, 2)
        return tensor


class CFHWToFCHW:
    """Convert from (C, F, H, W) to (F, C, H, W)."""
    
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.permute(1, 0, 2, 3)


class FCHWToCFHW:
    """Convert from (F, C, H, W) to (C, F, H, W)."""
    
    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.permute(1, 0, 2, 3)


class ToTensorMask:
    """Convert mask array to tensor."""
    
    def __call__(self, mask: np.ndarray) -> torch.Tensor:
        if mask.shape[-1] == 1:
            mask = mask.squeeze(-1)
        return torch.from_numpy(mask).to(torch.float32)


class DenseToOneHotMask:
    """Convert dense mask to one-hot format."""
    
    def __init__(self, num_classes: int, remove_zero_masks: bool = False):
        self.num_classes = num_classes
        self.remove_zero_masks = remove_zero_masks

    def __call__(self, mask: torch.Tensor) -> torch.Tensor:
        if self.remove_zero_masks:
            mask_oh = torch.nn.functional.one_hot(mask.long(), self.num_classes + 1)
            mask_oh = mask_oh[..., 1:]
        else:
            mask_oh = torch.nn.functional.one_hot(mask.long(), self.num_classes)
        
        # Rearrange to put classes first
        if mask_oh.dim() == 3:  # H W I -> I H W
            mask_oh = mask_oh.permute(2, 0, 1)
        elif mask_oh.dim() == 4:  # F H W I -> F I H W
            mask_oh = mask_oh.permute(0, 3, 1, 2)
        
        return mask_oh.to(torch.bool)


class MaskResize:
    """Resize mask using nearest neighbor interpolation."""
    
    def __init__(self, size: Tuple[int, int]):
        self.size = size

    def __call__(self, mask: torch.Tensor) -> torch.Tensor:
        # Add batch dim for interpolate
        if mask.dim() == 3:  # I H W
            mask = mask.unsqueeze(0)
            squeeze = True
        else:  # F I H W
            squeeze = False
        
        mask = mask.float()
        mask = torch.nn.functional.interpolate(
            mask, size=self.size, mode="nearest"
        )
        
        if squeeze:
            mask = mask.squeeze(0)
        
        return mask.bool()


class Denormalize:
    """Denormalize video for visualization."""
    
    def __init__(self, mean=SIGLIP_MEAN, std=SIGLIP_STD):
        self.mean = mean
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tensor: (F, C, H, W) normalized
        Returns:
            tensor: (F, C, H, W) in [0, 1]
        """
        # F C H W -> C F H W
        tensor = tensor.permute(1, 0, 2, 3)
        
        mean = torch.as_tensor(self.mean, dtype=tensor.dtype, device=tensor.device)
        std = torch.as_tensor(self.std, dtype=tensor.dtype, device=tensor.device)
        
        tensor = tensor * std[:, None, None, None] + mean[:, None, None, None]
        
        # C F H W -> F C H W
        return tensor.permute(1, 0, 2, 3)
