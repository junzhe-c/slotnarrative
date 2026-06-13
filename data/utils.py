"""
Data utilities.
"""

import logging
import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch

log = logging.getLogger(__name__)

DEFAULT_DATA_DIR = "./data"


def get_data_root_dir(error_on_missing_path: bool = False) -> Optional[str]:
    """Get data root directory from environment or default."""
    data_dir = os.environ.get("SLOT_VIDEO_DATA_DIR")
    if data_dir and not os.path.isdir(data_dir) and error_on_missing_path:
        raise ValueError(f"Path {data_dir} specified by SLOT_VIDEO_DATA_DIR does not exist")

    if data_dir is None and os.path.isdir(DEFAULT_DATA_DIR):
        data_dir = DEFAULT_DATA_DIR

    if data_dir is None and error_on_missing_path:
        raise ValueError(
            "No data root dir found. Set SLOT_VIDEO_DATA_DIR environment variable "
            f"or ensure {DEFAULT_DATA_DIR} exists."
        )

    return data_dir


def worker_init_function(worker_id: int, rank: Optional[int] = None) -> None:
    """Dataloader worker init function setting unique random seeds per worker."""
    global_rank = rank if rank is not None else 0
    process_seed = torch.initial_seed()
    base_seed = process_seed - worker_id
    
    log.debug(
        f"Initializing random number generators of process {global_rank} worker {worker_id} "
        f"with base seed {base_seed}"
    )
    
    ss = np.random.SeedSequence([base_seed, worker_id, global_rank])
    np.random.seed(ss.generate_state(4))
    
    torch_ss, stdlib_ss = ss.spawn(2)
    torch.manual_seed(torch_ss.generate_state(1, dtype=np.uint64)[0])
    stdlib_seed = (stdlib_ss.generate_state(2, dtype=np.uint64).astype(object) * [1 << 64, 1]).sum()
    random.seed(stdlib_seed)


def remap_dict(sample: Dict[str, Any], rename_dict: Dict[str, str]) -> Dict[str, Any]:
    """Rename keys in a dictionary."""
    for old_key, new_key in rename_dict.items():
        if old_key in sample:
            sample[new_key] = sample[old_key]
            del sample[old_key]
    return sample
