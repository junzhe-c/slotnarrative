"""
Data modules for training.
Supports WebDataset format for efficient data loading.
"""

import math
import os
import tempfile
from functools import partial
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pytorch_lightning as pl
import torch
import webdataset as wds
from torch.utils.data._utils import collate as torch_collate

from . import pipelines, transforms
from .utils import get_data_root_dir, worker_init_function


def build(config, data_dir: Optional[str] = None):
    """Build data module from config."""
    # Handle both Config objects and dicts
    if hasattr(config, 'get'):
        name = config.get("name", "WebdatasetDataModule")
    else:
        name = getattr(config, 'name', 'WebdatasetDataModule')
    
    if name == "WebdatasetDataModule":
        # Helper to get config values
        def get_val(key, default=None):
            if hasattr(config, 'get'):
                return config.get(key, default)
            return getattr(config, key, default)
        
        train_pipeline = None
        train_pipeline_cfg = get_val("train_pipeline")
        if train_pipeline_cfg:
            train_pipeline = pipelines.build(train_pipeline_cfg, shuffle=True)

        val_pipeline = None
        val_pipeline_cfg = get_val("val_pipeline")
        if val_pipeline_cfg:
            val_pipeline = pipelines.build(val_pipeline_cfg, shuffle=False)

        return WebdatasetDataModule(
            data_dir=data_dir,
            train_shards=get_val("train_shards"),
            val_shards=get_val("val_shards"),
            train_size=get_val("train_size"),
            val_size=get_val("val_size"),
            samples_per_epoch=get_val("samples_per_epoch"),
            infinite_train=get_val("infinite_train", False),
            train_pipeline=train_pipeline,
            val_pipeline=val_pipeline,
            batch_size=get_val("batch_size", 32),
            val_batch_size=get_val("val_batch_size"),
            num_workers=get_val("num_workers", 4),
            num_val_workers=get_val("num_val_workers"),
            auto_compute_size=get_val("auto_compute_size", False),
        )
    else:
        raise ValueError(f"Unknown data module: {name}")


class WebdatasetDataModule(pl.LightningDataModule):
    """DataModule for WebDataset format.
    
    Supports iteration-based training (default) or epoch-based training
    via samples_per_epoch argument.
    
    For validation, ensures each sample is seen exactly once by adding
    padding entries marked with BATCH_PADDING_MASK_KEY.
    """

    BATCH_PADDING_MASK_KEY = "batch_padding_mask"

    def __init__(
        self,
        data_dir: Optional[str] = None,
        train_shards: Optional[Union[str, List[str]]] = None,
        val_shards: Optional[Union[str, List[str]]] = None,
        train_size: Optional[int] = None,
        val_size: Optional[int] = None,
        samples_per_epoch: Optional[int] = None,
        infinite_train: bool = False,
        train_pipeline: Optional[pipelines.DataPipeline] = None,
        val_pipeline: Optional[pipelines.DataPipeline] = None,
        batch_size: int = 32,
        val_batch_size: Optional[int] = None,
        num_workers: int = 4,
        num_val_workers: Optional[int] = None,
        auto_compute_size: bool = False,
    ):
        super().__init__()
        self.data_dir = data_dir if data_dir else get_data_root_dir()

        # Process shard paths
        self.train_shards, self.num_train_shards = self._get_shards(train_shards)
        self.val_shards, self.num_val_shards = self._get_shards(val_shards)
        
        # Auto-compute dataset sizes if not provided (skip for infinite training)
        self.train_size = train_size
        self.val_size = val_size
        self.infinite_train = infinite_train
        
        if auto_compute_size and not infinite_train:
            if self.train_size is None and self.train_shards:
                self.train_size = self._compute_dataset_size(self.train_shards)
            if self.val_size is None and self.val_shards:
                self.val_size = self._compute_dataset_size(self.val_shards)
        
        self.samples_per_epoch = samples_per_epoch
        self.train_pipeline = train_pipeline
        self.val_pipeline = val_pipeline
        self.batch_size = batch_size
        self.val_batch_size = val_batch_size if val_batch_size is not None else batch_size
        self.num_train_workers = num_workers
        self.num_val_workers = num_val_workers if num_val_workers is not None else num_workers

        self.num_nodes = None  # Set lazily
    
    def _compute_dataset_size(self, shards: List[str]) -> int:
        """Compute exact dataset size by scanning all shards.
        
        Args:
            shards: List of shard paths
            
        Returns:
            Exact total number of samples
        """
        import tarfile
        
        if not shards:
            return 0
        
        total_samples = 0
        
        print(f"Computing dataset size from {len(shards)} shards...")
        
        for i, shard_path in enumerate(shards):
            try:
                # Count unique sample keys in the tar file
                # WebDataset uses format: sample_key.extension
                sample_keys = set()
                with tarfile.open(shard_path, 'r') as tar:
                    for member in tar.getmembers():
                        if member.isfile():
                            # Extract sample key (everything before the last dot)
                            name = member.name
                            if '.' in name:
                                key = name.rsplit('.', 1)[0]
                                sample_keys.add(key)
                total_samples += len(sample_keys)
                
                # Print progress every 20 shards
                if (i + 1) % 20 == 0 or (i + 1) == len(shards):
                    print(f"  Scanned {i + 1}/{len(shards)} shards, "
                          f"found {total_samples} samples so far...")
                          
            except Exception as e:
                print(f"Warning: Could not read shard {shard_path}: {e}")
                continue
        
        print(f"Dataset size: {total_samples} samples")
        
        return total_samples

    def _get_shards(self, shards) -> Tuple[Optional[List[str]], int]:
        """Process shard specification and return list of shard paths."""
        if shards is None:
            return None, 0
        
        # Convert to absolute path
        shards = self._to_abs_path(shards)
        
        # Expand URL patterns
        shards = wds.shardlists.expand_urls(shards)
        return shards, len(shards)

    def _to_abs_path(self, shards: str) -> str:
        """Convert relative shard path to absolute."""
        if os.path.isabs(shards) or "://" in shards:
            return shards
        if self.data_dir is not None:
            return os.path.join(self.data_dir, shards)
        raise ValueError(f"Relative path {shards} but no data_dir specified")

    def __str__(self) -> str:
        train_size = "?" if self.train_size is None else self.train_size
        val_size = "?" if self.val_size is None else self.val_size
        if self.infinite_train:
            samples_per_epoch = "infinite (step-based training)"
        elif self.samples_per_epoch:
            samples_per_epoch = f"{self.samples_per_epoch}"
        else:
            samples_per_epoch = f"full ({train_size})"
        return "\n".join([
            "WebdatasetDataModule",
            f"  - Train shards: {self.num_train_shards}",
            f"  - Train size: {train_size}",
            f"  - Val shards: {self.num_val_shards}",
            f"  - Val size: {val_size}",
            f"  - Samples per epoch: {samples_per_epoch}",
            f"  - Infinite train: {self.infinite_train}",
            f"  - Batch size: {self.batch_size}",
            f"  - Val batch size: {self.val_batch_size}",
            f"  - Num workers: {self.num_train_workers}",
        ])

    def _verify_settings(self):
        """Verify settings for distributed training."""
        if self.num_nodes is not None:
            return

        self.num_nodes = wds.utils.pytorch_worker_info()[1]

        if self.num_nodes > 1 and self.val_shards and self.val_size is None:
            raise ValueError("Need val_size for distributed validation")

    @staticmethod
    def _filter_keys(
        input_dict: Dict[str, Any], 
        prefixes_to_keep: Tuple[str, ...]
    ) -> Dict[str, Any]:
        """Filter dictionary to keep only specified key prefixes."""
        # Convert to tuple if it's a list
        if isinstance(prefixes_to_keep, list):
            prefixes_to_keep = tuple(prefixes_to_keep)
        prefixes = ("_",) + prefixes_to_keep  # Always keep underscore keys
        return {
            k: v for k, v in input_dict.items()
            if any(k.startswith(p) for p in prefixes)
        }

    @staticmethod
    def _remove_extensions(input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Remove file extensions from dictionary keys."""
        return {k.split(".")[0]: v for k, v in input_dict.items()}

    @staticmethod
    def _pad(
        dataset: Iterable[Dict[str, Any]], 
        n_samples: int
    ) -> Iterable[Dict[str, Any]]:
        """Pad dataset to exact number of samples."""
        example = None
        count = 0
        
        for sample in dataset:
            if example is None:
                example = sample
            count += 1
            yield {**sample, WebdatasetDataModule.BATCH_PADDING_MASK_KEY: np.array(False)}

        # Add padding samples
        while count < n_samples:
            if example is None:
                sample = {}
            else:
                sample = {
                    k: WebdatasetDataModule._get_padding_value(v)
                    for k, v in example.items()
                }
            sample[WebdatasetDataModule.BATCH_PADDING_MASK_KEY] = np.array(True)
            count += 1
            yield sample

    @staticmethod
    def _get_padding_value(value: Any):
        """Get padding value for a given type."""
        if isinstance(value, str):
            return "PADDING"
        elif isinstance(value, torch.Tensor):
            return torch.zeros_like(value)
        else:
            return np.zeros_like(value)

    def _get_max_samples_per_worker(
        self, 
        dataset_size: int, 
        num_shards: int, 
        num_workers: int
    ) -> int:
        """Estimate upper bound on samples per worker."""
        num_workers = max(num_workers, 1)
        max_samples_per_shard = int(math.ceil(dataset_size / num_shards))
        max_shards_per_node = int(math.ceil(num_shards / self.num_nodes))
        max_shards_per_worker = int(math.ceil(max_shards_per_node / num_workers))
        return max_shards_per_worker * max_samples_per_shard

    def _get_dataset(
        self,
        shards: List[str],
        shuffle: bool = False,
        pipeline: Optional[pipelines.DataPipeline] = None,
        padded_size_per_worker: Optional[int] = None,
    ):
        """Create dataset from shards.
        
        For training (shuffle=True): uses ResampledShards for shard-level randomization.
        For validation (shuffle=False): uses SimpleShardList with node/worker splitting.
        """
        if shuffle:
            # For training: use ResampledShards for shard-level resampling
            # Each worker samples shards with replacement, providing better randomization
            shardlist = wds.shardlists.ResampledShards(shards, deterministic=True)
            dataset = wds.FluidWrapper(shardlist)
            # Note: ResampledShards already handles worker distribution internally
        else:
            # For validation: use SimpleShardList with explicit splitting
            shardlist = wds.shardlists.SimpleShardList(shards)
            dataset = wds.FluidWrapper(shardlist)
            
            # Add node/worker splitting for proper distributed validation
            splitter = (
                wds.shardlists.split_by_node 
                if self.num_nodes > 1 
                else wds.shardlists.single_node_only
            )
            dataset.append(splitter)
            dataset.append(wds.shardlists.split_by_worker)

        # Add tar file reading
        dataset.append(wds.tariterators.tarfile_to_samples(handler=wds.filters.reraise_exception))

        # Filter keys if pipeline specifies
        if pipeline and pipeline.keys is not None:
            dataset = dataset.map(
                partial(self._filter_keys, prefixes_to_keep=pipeline.keys)
            )

        # Decode and remove extensions
        dataset = dataset.decode("rgb").map(self._remove_extensions)

        # Add padding for validation
        if padded_size_per_worker is not None:
            dataset = dataset.compose(
                partial(self._pad, n_samples=padded_size_per_worker)
            )
            dataset = dataset.with_length(padded_size_per_worker)

        # Apply pipeline transforms
        if pipeline:
            dataset = pipeline.apply(dataset)
            if padded_size_per_worker:
                num_samples = pipeline.get_num_samples(padded_size_per_worker)
                if num_samples:
                    dataset = dataset.with_length(num_samples)

        return dataset

    def _get_dataloader(
        self,
        dataset,
        batch_size: int,
        num_workers: int,
        num_samples_per_epoch: Optional[int] = None,
        partial_batches: bool = False,
        is_train: bool = True,
        shuffle: bool = False,  # Note: shuffle is handled in pipeline, not here
    ):
        """Create dataloader from dataset."""
        # Note: Do NOT add shuffle here - it's already done in the pipeline
        # via shuffle_size config. Adding shuffle(1000) here would cause
        # massive memory usage (buffering 1000 video samples × ~42MB each)
        
        # Batch within workers
        dataset_batched = dataset.batched(
            batch_size, 
            partial=partial_batches, 
            collation_fn=torch_collate.default_collate
        )

        # Adjust WebLoader settings for infinite training
        if is_train and self.infinite_train:
            dataloader = wds.WebLoader(
                dataset_batched,
                num_workers=num_workers,
                batch_size=None,
                worker_init_fn=worker_init_function,
                persistent_workers=num_workers > 0,        # Keep workers alive across iterations
                pin_memory=(self.num_nodes > 1 and torch.cuda.is_available()),       # Use pinned memory for faster GPU transfer
                prefetch_factor=2 if num_workers > 0 else None,  # Prefetch next batches
            )
            # Repeat infinitely for step-based training
            dataloader = dataloader.repeat()
            return dataloader
        else:
            # For epoch-based training or validation: use optimized settings
            # For validation, use more conservative memory settings to avoid OOM
            is_validation = not is_train
            dataloader = wds.WebLoader(
                dataset_batched,
                num_workers=num_workers,
                batch_size=None,
                worker_init_fn=worker_init_function,
                persistent_workers=num_workers > 0 and not is_validation,  # Disable for validation
                pin_memory=torch.cuda.is_available() and not is_validation,  # Disable for validation
                prefetch_factor=1 if (num_workers > 0 and not is_validation) else None,  # Reduce for validation
            )

        if num_samples_per_epoch is not None:
            num_batches = num_samples_per_epoch // (batch_size * self.num_nodes)
            if partial_batches:
                num_batches = int(math.ceil(num_samples_per_epoch / (batch_size * self.num_nodes)))
                dataloader = dataloader.with_epoch(num_batches)
            else:
                dataloader = dataloader.repeat(2).with_epoch(num_batches)
            dataloader = dataloader.with_length(num_batches)
        else:
            # When samples_per_epoch is None, use train_size if available
            if is_train:
                if self.train_size is not None:
                    estimated_samples = self.train_size
                else:
                    # Estimate: assume ~68 samples per shard for MOVi
                    estimated_samples = self.num_train_shards * 68
                num_batches = max(1, estimated_samples // (batch_size * self.num_nodes))
                dataloader = dataloader.repeat(2).with_epoch(num_batches)
                dataloader = dataloader.with_length(num_batches)
            else:
                # For validation without specified size, estimate from shards
                estimated_samples = self.num_val_shards * 68
                num_batches = max(1, int(math.ceil(estimated_samples / (batch_size * self.num_nodes))))
                dataloader = dataloader.with_epoch(num_batches)
                dataloader = dataloader.with_length(num_batches)

        return dataloader

    def train_dataloader(self):
        self._verify_settings()
        if self.train_shards is None:
            raise ValueError("No training shards specified")

        dataset = self._get_dataset(
            self.train_shards,
            shuffle=True,
            pipeline=self.train_pipeline,
        )

        return self._get_dataloader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_train_workers,
            num_samples_per_epoch=self.samples_per_epoch,
            partial_batches=False,
            is_train=True,
            shuffle=True,  # Enable shuffle in dataloader
        )

    def val_dataloader(self):
        self._verify_settings()
        if self.val_shards is None:
            raise ValueError("No validation shards specified")

        padded_size = None
        if self.val_size:
            padded_size = self._get_max_samples_per_worker(
                self.val_size, 
                self.num_val_shards, 
                self.num_val_workers
            )

        dataset = self._get_dataset(
            self.val_shards,
            shuffle=False,
            pipeline=self.val_pipeline,
            padded_size_per_worker=padded_size,
        )

        try:
            num_samples = len(dataset) * self.num_nodes * max(self.num_val_workers, 1)
        except TypeError:
            num_samples = None

        return self._get_dataloader(
            dataset,
            batch_size=self.val_batch_size,
            num_workers=self.num_val_workers,
            num_samples_per_epoch=num_samples,
            partial_batches=True,
            is_train=False,
            shuffle=False,
        )
