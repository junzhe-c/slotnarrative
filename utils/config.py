"""
Configuration utilities.
Handles loading, merging, and accessing config files.
"""

import os
import yaml
from typing import Dict, Any, Optional, Union
from pathlib import Path


class Config(dict):
    """
    Configuration class with attribute-style access.
    
    Supports nested access like: config.model.num_slots
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, value in self.items():
            if isinstance(value, dict):
                self[key] = Config(value)
    
    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"Config has no attribute '{key}'")
    
    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value
    
    def __delattr__(self, key: str) -> None:
        try:
            del self[key]
        except KeyError:
            raise AttributeError(f"Config has no attribute '{key}'")
    
    def get_nested(self, key: str, default: Any = None) -> Any:
        """
        Get nested value using dot notation.
        
        Example: config.get_nested('model.slot_attention.num_slots')
        """
        keys = key.split('.')
        value = self
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value
    
    def set_nested(self, key: str, value: Any) -> None:
        """
        Set nested value using dot notation.
        
        Example: config.set_nested('model.slot_attention.num_slots', 16)
        """
        keys = key.split('.')
        obj = self
        for k in keys[:-1]:
            if k not in obj:
                obj[k] = Config()
            obj = obj[k]
        obj[keys[-1]] = value
    
    def to_dict(self) -> Dict:
        """Convert to regular dict recursively."""
        result = {}
        for key, value in self.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result
    
    def __repr__(self) -> str:
        return f"Config({super().__repr__()})"


def load_config(path: Union[str, Path]) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        path: Path to YAML config file
        
    Returns:
        Config object
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with open(path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    return Config(config_dict)


def merge_configs(base: Config, override: Config) -> Config:
    """
    Recursively merge two configs, with override taking precedence.
    
    Args:
        base: Base configuration
        override: Override configuration
        
    Returns:
        Merged configuration
    """
    result = Config(base.to_dict())
    
    for key, value in override.items():
        if key in result and isinstance(result[key], Config) and isinstance(value, (dict, Config)):
            result[key] = merge_configs(result[key], Config(value) if isinstance(value, dict) else value)
        else:
            result[key] = value
    
    return result


def save_config(config: Config, path: Union[str, Path]) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration to save
        path: Output path
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w') as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, sort_keys=False)


def get_config(
    config_path: Optional[str] = None,
    overrides: Optional[Dict] = None,
) -> Config:
    """
    Get configuration with optional overrides.
    
    Args:
        config_path: Path to config file (default: configs/default.yaml)
        overrides: Dictionary of overrides
        
    Returns:
        Final configuration
    """
    # Default config path
    if config_path is None:
        project_root = Path(__file__).parent.parent
        config_path = project_root / 'configs' / 'default.yaml'
    
    config = load_config(config_path)
    
    # Apply overrides
    if overrides:
        override_config = Config(overrides)
        config = merge_configs(config, override_config)
    
    return config


def config_to_args_string(config: Config) -> str:
    """
    Convert config to command line args string for logging.
    
    Args:
        config: Configuration
        
    Returns:
        String representation
    """
    def flatten(d: Dict, parent_key: str = '') -> Dict:
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}.{k}" if parent_key else k
            if isinstance(v, (dict, Config)):
                items.extend(flatten(v, new_key).items())
            else:
                items.append((new_key, v))
        return dict(items)
    
    flat = flatten(config.to_dict())
    return ' '.join([f"--{k}={v}" for k, v in flat.items()])
