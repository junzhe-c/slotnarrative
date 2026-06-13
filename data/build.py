"""
Dataset builder utilities.
Factory functions for creating datasets and dataloaders.
"""

from typing import Dict, Optional, Tuple, Union
import torch
from torch.utils.data import DataLoader, ConcatDataset

from .movi_dataset import MOViDataset, MOViWebDataset, create_movi_dataloader
from .transforms import VideoTransform


def build_dataset(
    config: Dict,
    split: str = 'train',
) -> torch.utils.data.Dataset:
    """
    Build dataset from config.
    
    Args:
        config: Configuration dictionary with dataset settings
        split: 'train' or 'validation'
        
    Returns:
        Dataset instance
        
    Config example:
        dataset:
            name: 'movi'
            level: 'e'
            num_frames: 16
            image_size: [224, 224]
            max_samples: null  # or int for debugging
    """
    dataset_config = config.get('dataset', config)
    
    name = dataset_config.get('name', 'movi')
    num_frames = dataset_config.get('num_frames', 16)
    image_size = dataset_config.get('image_size', [224, 224])
    
    if isinstance(image_size, list):
        image_size = tuple(image_size)
    
    # Create transform
    transform = VideoTransform(
        image_size=image_size,
        normalize_type='siglip',
        augment=(split == 'train'),
        random_flip=dataset_config.get('random_flip', False),
        color_jitter=dataset_config.get('color_jitter', False),
    )
    
    if name == 'movi':
        dataset = MOViDataset(
            level=dataset_config.get('level', 'e'),
            split=split,
            num_frames=num_frames,
            image_size=image_size,
            transform=transform,
            max_samples=dataset_config.get('max_samples', None),
            cache_dir=dataset_config.get('cache_dir', None),
        )
    else:
        raise ValueError(f"Unknown dataset: {name}")
    
    return dataset


def build_dataloader(
    config: Dict,
    split: str = 'train',
) -> DataLoader:
    """
    Build dataloader from config.
    
    Args:
        config: Configuration dictionary
        split: 'train' or 'validation'
        
    Returns:
        DataLoader instance
        
    Config example:
        dataset:
            name: 'movi'
            level: 'e'
            num_frames: 16
            image_size: [224, 224]
        
        train:
            batch_size: 4
            num_workers: 4
    """
    dataset = build_dataset(config, split)
    
    train_config = config.get('train', {})
    batch_size = train_config.get('batch_size', 4)
    num_workers = train_config.get('num_workers', 4)
    
    # Adjust for validation
    if split == 'validation':
        batch_size = train_config.get('val_batch_size', batch_size)
        shuffle = False
        drop_last = False
    else:
        shuffle = True
        drop_last = True
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
    )
    
    return loader


def get_dataset_info(dataset: torch.utils.data.Dataset) -> Dict:
    """
    Get information about a dataset.
    
    Args:
        dataset: Dataset instance
        
    Returns:
        Dictionary with dataset info
    """
    info = {
        'length': len(dataset),
        'type': type(dataset).__name__,
    }
    
    # Get sample info
    if len(dataset) > 0:
        sample = dataset[0]
        if 'video' in sample:
            video = sample['video']
            info['video_shape'] = list(video.shape)
            info['video_dtype'] = str(video.dtype)
            info['video_range'] = [video.min().item(), video.max().item()]
        
        if 'segmentation' in sample:
            seg = sample['segmentation']
            info['segmentation_shape'] = list(seg.shape)
            info['num_objects'] = seg.max().item() + 1
    
    return info
