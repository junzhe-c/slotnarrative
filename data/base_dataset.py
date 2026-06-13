"""
Base dataset class for video data.
Defines the interface that all video datasets should follow.
"""

from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional
import torch
from torch.utils.data import Dataset


class BaseVideoDataset(Dataset, ABC):
    """
    Abstract base class for video datasets.
    
    All video datasets should return data in the format:
    {
        'video': torch.Tensor of shape (T, C, H, W),
        'video_id': str or int,
        'metadata': dict (optional)
    }
    """
    
    def __init__(
        self,
        num_frames: int = 16,
        frame_stride: int = 1,
        image_size: Tuple[int, int] = (224, 224),
        transform: Optional[callable] = None,
    ):
        """
        Args:
            num_frames: Number of frames to sample from each video
            frame_stride: Stride between sampled frames
            image_size: Target size (H, W) for frames
            transform: Optional transform to apply to videos
        """
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.image_size = image_size
        self.transform = transform
    
    @abstractmethod
    def __len__(self) -> int:
        """Return the total number of videos in the dataset."""
        pass
    
    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Load and return a video sample.
        
        Args:
            idx: Index of the video to load
            
        Returns:
            Dictionary containing:
                - 'video': Tensor of shape (T, C, H, W)
                - 'video_id': Identifier for the video
                - 'metadata': Optional additional information
        """
        pass
    
    def sample_frame_indices(
        self, 
        total_frames: int, 
        num_frames: Optional[int] = None,
        stride: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Sample frame indices from a video.
        
        Args:
            total_frames: Total number of frames in the video
            num_frames: Number of frames to sample (default: self.num_frames)
            stride: Stride between frames (default: self.frame_stride)
            
        Returns:
            Tensor of frame indices
        """
        num_frames = num_frames or self.num_frames
        stride = stride or self.frame_stride
        
        # Calculate the span needed
        span = (num_frames - 1) * stride + 1
        
        if span <= total_frames:
            # Can sample with desired stride
            # Random start point
            max_start = total_frames - span
            start = torch.randint(0, max_start + 1, (1,)).item() if max_start > 0 else 0
            indices = torch.arange(start, start + span, stride)
        else:
            # Video too short, sample uniformly
            indices = torch.linspace(0, total_frames - 1, num_frames).long()
        
        return indices
    
    def uniform_sample_indices(
        self,
        total_frames: int,
        num_frames: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Uniformly sample frame indices from a video.
        
        Args:
            total_frames: Total number of frames in the video
            num_frames: Number of frames to sample
            
        Returns:
            Tensor of frame indices
        """
        num_frames = num_frames or self.num_frames
        indices = torch.linspace(0, total_frames - 1, num_frames).long()
        return indices
