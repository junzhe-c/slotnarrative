"""
Video transforms.
Adapted from torchvision transforms_video.
"""

import numbers
import random
from typing import Tuple

import torch
from torchvision.transforms import RandomCrop, RandomResizedCrop

__all__ = [
    "RandomCropVideo",
    "RandomResizedCropVideo", 
    "CenterCropVideo",
    "CenterFullCropVideo",
    "NormalizeVideo",
    "DenormalizeVideo",
    "ToTensorVideo",
    "FromTensorVideo",
    "RandomHorizontalFlipVideo",
    "ResizeVideo",
]


def _is_tensor_video_clip(clip: torch.Tensor) -> bool:
    if not torch.is_tensor(clip):
        raise TypeError(f"clip should be Tensor. Got {type(clip)}")
    if not clip.ndimension() == 4:
        raise ValueError(f"clip should be 4D. Got {clip.dim()}D")
    return True


class RandomCropVideo(RandomCrop):
    """Random crop for video tensors."""
    
    def __init__(self, size):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip: Video clip (C, F, H, W)
        Returns:
            Cropped clip (C, F, OH, OW)
        """
        i, j, h, w = self.get_params(clip, self.size)
        return clip[..., i:i+h, j:j+w]


class RandomResizedCropVideo(RandomResizedCrop):
    """Random resized crop for video tensors."""
    
    def __init__(
        self,
        size,
        scale=(0.08, 1.0),
        ratio=(3.0/4.0, 4.0/3.0),
        interpolation_mode="bilinear",
    ):
        if isinstance(size, tuple):
            if len(size) != 2:
                raise ValueError(f"size should be (height, width), got {size}")
            self.size = size
        else:
            self.size = (size, size)

        self.interpolation_mode = interpolation_mode
        self.scale = scale
        self.ratio = ratio

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip: Video clip (C, F, H, W)
        Returns:
            Cropped and resized clip (C, F, H, W)
        """
        i, j, h, w = self.get_params(clip, self.scale, self.ratio)
        clip = clip[..., i:i+h, j:j+w]
        return torch.nn.functional.interpolate(
            clip, size=self.size, mode=self.interpolation_mode, align_corners=False
        )


class CenterCropVideo:
    """Center crop for video tensors."""
    
    def __init__(self, crop_size):
        if isinstance(crop_size, numbers.Number):
            self.crop_size = (int(crop_size), int(crop_size))
        else:
            self.crop_size = crop_size

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip: Video clip (C, F, H, W)
        Returns:
            Center cropped clip (C, F, crop_size, crop_size)
        """
        _is_tensor_video_clip(clip)
        h, w = clip.size(-2), clip.size(-1)
        th, tw = self.crop_size
        
        if h < th or w < tw:
            raise ValueError("height and width must be >= crop_size")

        i = int(round((h - th) / 2.0))
        j = int(round((w - tw) / 2.0))
        return clip[..., i:i+th, j:j+tw]


class CenterFullCropVideo:
    """Center crop to square using the shorter side."""
    
    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip: Video clip (C, F, H, W)
        Returns:
            Square center cropped clip
        """
        min_size = int(min(clip.shape[-2:]))
        crop_size = (min_size, min_size)
        h, w = clip.size(-2), clip.size(-1)
        i = int(round((h - min_size) / 2.0))
        j = int(round((w - min_size) / 2.0))
        return clip[..., i:i+min_size, j:j+min_size]


class NormalizeVideo:
    """Normalize video by mean and std."""
    
    def __init__(self, mean, std, inplace=False):
        self.mean = mean
        self.std = std
        self.inplace = inplace

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip: Video clip (C, F, H, W)
        Returns:
            Normalized clip
        """
        _is_tensor_video_clip(clip)
        if not self.inplace:
            clip = clip.clone()
        mean = torch.as_tensor(self.mean, dtype=clip.dtype, device=clip.device)
        std = torch.as_tensor(self.std, dtype=clip.dtype, device=clip.device)
        clip.sub_(mean[:, None, None, None]).div_(std[:, None, None, None])
        return clip


class DenormalizeVideo:
    """Denormalize video (inverse of NormalizeVideo)."""
    
    def __init__(self, mean, std):
        self.mean = [-m / s for m, s in zip(mean, std)]
        self.std = [1 / s for s in std]

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        _is_tensor_video_clip(clip)
        clip = clip.clone()
        mean = torch.as_tensor(self.mean, dtype=clip.dtype, device=clip.device)
        std = torch.as_tensor(self.std, dtype=clip.dtype, device=clip.device)
        clip.sub_(mean[:, None, None, None]).div_(std[:, None, None, None])
        return clip


class ToTensorVideo:
    """Convert uint8 video to float tensor and permute dimensions."""
    
    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip: (F, H, W, C) uint8
        Returns:
            clip: (C, F, H, W) float
        """
        if not clip.dtype == torch.uint8:
            raise TypeError(f"clip should be uint8, got {clip.dtype}")
        return clip.float().permute(3, 0, 1, 2) / 255.0


class FromTensorVideo:
    """Convert float tensor back to uint8 video."""
    
    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip: (C, F, H, W) float
        Returns:
            clip: (F, H, W, C) uint8
        """
        if not clip.dtype == torch.float:
            raise TypeError(f"clip should be float, got {clip.dtype}")
        clip = clip.permute(1, 2, 3, 0)  # C F H W -> F H W C
        return (clip * 255.0).byte()


class RandomHorizontalFlipVideo:
    """Random horizontal flip for video."""
    
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip: (C, F, H, W)
        Returns:
            Flipped clip
        """
        if random.random() < self.p:
            clip = clip.flip(-1)
        return clip


class ResizeVideo:
    """Resize video to target size."""
    
    def __init__(self, size, mode="bilinear", clamp_zero_one=False):
        if isinstance(size, int):
            self.size = (size, size)
        else:
            self.size = size
        self.mode = mode
        self.clamp_zero_one = clamp_zero_one

    def __call__(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            clip: (C, F, H, W)
        Returns:
            Resized clip (C, F, H', W')
        """
        clip = torch.nn.functional.interpolate(
            clip, size=self.size, mode=self.mode, align_corners=False
        )
        if self.clamp_zero_one and self.mode == "bicubic":
            clip = torch.clamp(clip, min=0, max=1)
        return clip
