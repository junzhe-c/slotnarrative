"""
Data pipelines for video processing.
Handles chunking, shuffling, and transform application.
"""

import abc
from functools import partial
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import numpy as np
import webdataset as wds

from . import transforms


def build(config, shuffle: bool = False, **kwargs):
    """Build data pipeline from config."""
    name = config.get("name", "VideoPipeline")
    
    tfs = None
    if config.get("transforms"):
        tfs = transforms.build(config["transforms"])
    
    if name in ("video", "VideoPipeline"):
        shuffle_size = config.get("shuffle_size", 100)
        chunk_size = config.get("chunk_size", 16)
        
        return VideoPipeline(
            transforms=tfs,
            keys=config.get("keys"),
            video_size=config.get("video_size"),
            chunk_size=chunk_size,
            use_chunks=config.get("use_chunks", True),
            sample_one_chunk_per_video=config.get("sample_one_chunk_per_video", False),
            shuffle=shuffle or config.get("shuffle", False),
            shuffle_size=shuffle_size,
        )
    else:
        raise ValueError(f"Unknown pipeline: {name}")


class DataPipeline(abc.ABC):
    """Abstract base class for data pipelines."""
    
    def __init__(self, keys: Optional[Tuple[str, ...]] = None):
        self._keys = keys

    @property
    def keys(self) -> Optional[Tuple[str, ...]]:
        """Keys of properties to keep after filtering."""
        return self._keys

    @abc.abstractmethod
    def get_num_samples(self, num_orig_samples: int) -> Optional[int]:
        """Number of samples after pipeline, given original count."""
        ...

    @abc.abstractmethod
    def apply(self, dataset: wds.WebDataset) -> wds.WebDataset:
        """Apply pipeline to dataset."""
        ...


class VideoPipeline(DataPipeline):
    """Pipeline for video data with chunking support."""
    
    def __init__(
        self,
        transforms: Optional[Dict[str, Callable]] = None,
        keys: Optional[Tuple[str, ...]] = None,
        video_size: Optional[int] = None,
        chunk_size: int = 16,
        use_chunks: bool = True,
        sample_one_chunk_per_video: bool = False,
        shuffle: bool = False,
        shuffle_size: int = 100,
    ):
        # Default keys for MOVi dataset
        if keys is None:
            keys = ("video", "segmentations")
        super().__init__(keys)
        
        self.transforms = transforms
        self.video_size = video_size
        self.chunk_size = chunk_size
        self.use_chunks = use_chunks
        self.sample_one_chunk_per_video = sample_one_chunk_per_video
        self.shuffle = shuffle
        self.shuffle_size = shuffle_size
        
        if sample_one_chunk_per_video and not use_chunks:
            raise ValueError("sample_one_chunk_per_video requires use_chunks=True")

    def get_num_samples(self, num_orig_samples: int) -> Optional[int]:
        if self.use_chunks:
            if self.sample_one_chunk_per_video:
                return num_orig_samples
            elif self.video_size is not None:
                return num_orig_samples * (self.video_size // self.chunk_size)
        return num_orig_samples

    def apply(self, dataset: wds.WebDataset) -> wds.WebDataset:
        if self.use_chunks:
            # Split videos into chunks
            shuffle = self.shuffle or self.sample_one_chunk_per_video
            split_fn = partial(
                split_to_chunks,
                keys_to_split=self.keys,
                chunk_size=self.chunk_size,
                shuffle=shuffle,
                one_chunk_per_video=self.sample_one_chunk_per_video,
            )
            dataset = dataset.compose(split_fn)

        if self.shuffle:
            dataset = dataset.shuffle(self.shuffle_size)

        if self.transforms is not None:
            dataset = dataset.map_dict(**self.transforms)

        return dataset


def split_to_chunks(
    data: Iterable[Dict[str, Any]],
    keys_to_split: Tuple[str, ...],
    chunk_size: int,
    shuffle: bool = False,
    one_chunk_per_video: bool = False,
    axis: int = 0,
) -> Iterable[Dict[str, Any]]:
    """Split video into temporal chunks.
    
    Args:
        data: Iterable of video samples
        keys_to_split: Keys containing temporal data to chunk
        chunk_size: Number of frames per chunk
        shuffle: Whether to shuffle chunk order
        one_chunk_per_video: Only yield one random chunk per video
        axis: Temporal axis in the arrays
        
    Yields:
        Chunked samples
    """
    for sample in data:
        key = sample["__key__"]
        
        # Get video length from first key
        first_key = keys_to_split[0]
        if first_key not in sample:
            # Key not present, yield sample as-is
            yield sample
            continue
            
        video_size = sample[first_key].shape[axis]
        num_chunks = video_size // chunk_size
        
        if num_chunks == 0:
            # Video shorter than chunk_size, yield as-is
            yield sample
            continue

        # Split each key into chunks
        data_chunks = {}
        for k in keys_to_split:
            if k in sample:
                chunks = np.array_split(
                    sample[k],
                    range(chunk_size, video_size, chunk_size),
                    axis=axis,
                )[:num_chunks]
                data_chunks[k] = chunks

        # Determine chunk order
        if shuffle:
            chunk_ids = np.random.permutation(num_chunks)
        else:
            chunk_ids = list(range(num_chunks))

        if one_chunk_per_video:
            chunk_ids = chunk_ids[:1]

        # Yield chunks
        for chunk_id in chunk_ids:
            chunked_sample = {"__key__": f"{key}_{chunk_id}"}
            
            # Add chunked data
            for k, chunks in data_chunks.items():
                chunked_sample[k] = chunks[chunk_id]
            
            # Copy non-chunked data
            for k, v in sample.items():
                if k not in keys_to_split and k != "__key__":
                    chunked_sample[k] = v
            
            yield chunked_sample
