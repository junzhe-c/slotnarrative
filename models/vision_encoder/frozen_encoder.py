"""
Frozen vision encoders for feature extraction.

Supports SigLIP (used by LLaVA-OneVision) and CLIP.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
import logging

log = logging.getLogger(__name__)


class FrozenSigLIP(nn.Module):
    """
    Frozen SigLIP vision encoder.
    
    Extracts patch features from images without updating encoder weights.
    Compatible with LLaVA-OneVision which uses SigLIP as vision backbone.
    
    Args:
        model_name: HuggingFace model name
        output_hidden_states: Whether to output hidden states from all layers
        select_layer: Which layer's features to use (-1 for last, -2 for second last)
    """
    
    def __init__(
        self,
        model_name: str = "google/siglip-so400m-patch14-384",
        output_hidden_states: bool = False,
        select_layer: int = -1,
    ):
        super().__init__()
        
        self.model_name = model_name
        self.select_layer = select_layer
        self.output_hidden_states = output_hidden_states
        
        self._load_model()
        self._freeze()
    
    def _load_model(self):
        """Load SigLIP model from HuggingFace."""
        try:
            from transformers import SiglipVisionModel, SiglipImageProcessor
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")
        
        log.info(f"Loading SigLIP: {self.model_name}")
        
        self.model = SiglipVisionModel.from_pretrained(self.model_name)
        self.processor = SiglipImageProcessor.from_pretrained(self.model_name)
        
        # Get model config
        self.hidden_size = self.model.config.hidden_size
        self.patch_size = self.model.config.patch_size
        self.image_size = self.model.config.image_size
        self.num_patches = (self.image_size // self.patch_size) ** 2
        
        log.info(f"  Hidden size: {self.hidden_size}")
        log.info(f"  Patch size: {self.patch_size}")
        log.info(f"  Image size: {self.image_size}")
        log.info(f"  Num patches: {self.num_patches}")
    
    def _freeze(self):
        """Freeze all parameters."""
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
    
    def train(self, mode: bool = True):
        """Override train to keep model in eval mode."""
        # Keep the module in training mode for dropout etc, but model stays eval
        super().train(mode)
        self.model.eval()
        return self
    
    @torch.no_grad()
    def forward(
        self, 
        pixel_values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract features from images.
        
        Args:
            pixel_values: Preprocessed images (B, C, H, W)
                         Should be normalized with SigLIP stats
                         
        Returns:
            Patch features (B, N, D) where N is number of patches
        """
        outputs = self.model(
            pixel_values=pixel_values,
            output_hidden_states=self.output_hidden_states,
        )
        
        if self.output_hidden_states:
            # Get features from selected layer
            hidden_states = outputs.hidden_states
            features = hidden_states[self.select_layer]
        else:
            # Use last hidden state
            features = outputs.last_hidden_state
        
        return features
    
    def get_output_dim(self) -> int:
        """Get output feature dimension."""
        return self.hidden_size
    
    def get_num_patches(self) -> int:
        """Get number of output patches."""
        return self.num_patches


class FrozenCLIP(nn.Module):
    """
    Frozen CLIP vision encoder.
    
    Alternative to SigLIP for feature extraction.
    
    Args:
        model_name: HuggingFace model name
        select_layer: Which layer's features to use
    """
    
    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14-336",
        select_layer: int = -1,
    ):
        super().__init__()
        
        self.model_name = model_name
        self.select_layer = select_layer
        
        self._load_model()
        self._freeze()
    
    def _load_model(self):
        """Load CLIP model from HuggingFace."""
        try:
            from transformers import CLIPVisionModel, CLIPImageProcessor
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")
        
        log.info(f"Loading CLIP: {self.model_name}")
        
        self.model = CLIPVisionModel.from_pretrained(self.model_name)
        self.processor = CLIPImageProcessor.from_pretrained(self.model_name)
        
        self.hidden_size = self.model.config.hidden_size
        self.patch_size = self.model.config.patch_size
        self.image_size = self.model.config.image_size
        self.num_patches = (self.image_size // self.patch_size) ** 2
        
        log.info(f"  Hidden size: {self.hidden_size}")
        log.info(f"  Num patches: {self.num_patches}")
    
    def _freeze(self):
        """Freeze all parameters."""
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
    
    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self
    
    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Extract features from images.
        
        Args:
            pixel_values: (B, C, H, W)
            
        Returns:
            Patch features (B, N, D), excluding CLS token
        """
        outputs = self.model(
            pixel_values=pixel_values,
            output_hidden_states=True,
        )
        
        hidden_states = outputs.hidden_states
        features = hidden_states[self.select_layer]
        
        # Remove CLS token (first token)
        features = features[:, 1:, :]
        
        return features
    
    def get_output_dim(self) -> int:
        return self.hidden_size
    
    def get_num_patches(self) -> int:
        return self.num_patches


class DummyVisionEncoder(nn.Module):
    """
    Lightweight trainable vision encoder for toy experiments.
    
    Converts images into patch tokens using a small convolutional stack.
    Useful for quick end-to-end tests without downloading large backbones.
    """

    def __init__(
        self,
        image_size: int = 64,
        patch_size: int = 8,
        hidden_dim: int = 128,
        num_layers: int = 3,
    ):
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"

        layers = []
        in_channels = 3
        for i in range(max(num_layers - 1, 1)):
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            in_channels = hidden_dim
        self.stem = nn.Sequential(*layers)

        self.patch_embed = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

        self.hidden_size = hidden_dim
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size * self.grid_size

    def _resize(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if pixel_values.shape[-1] == self.image_size and pixel_values.shape[-2] == self.image_size:
            return pixel_values
        return F.interpolate(
            pixel_values,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = self._resize(pixel_values)
        x = self.stem(x)
        x = self.patch_embed(x)
        B, D, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, D)
        return tokens

    def get_output_dim(self) -> int:
        return self.hidden_size

    def get_num_patches(self) -> int:
        return self.num_patches


def build_vision_encoder(
    name: str = "siglip",
    model_name: Optional[str] = None,
    **kwargs,
) -> nn.Module:
    """
    Build a frozen vision encoder.
    
    Args:
        name: 'siglip', 'clip', or 'dummy'
        model_name: HuggingFace model name (optional)
        **kwargs: Additional arguments
        
    Returns:
        Vision encoder module
    """
    if name.lower() == "siglip":
        default_model = "google/siglip-so400m-patch14-384"
        return FrozenSigLIP(
            model_name=model_name or default_model,
            **kwargs,
        )
    elif name.lower() == "clip":
        default_model = "openai/clip-vit-large-patch14-336"
        return FrozenCLIP(
            model_name=model_name or default_model,
            **kwargs,
        )
    elif name.lower() == "dummy":
        return DummyVisionEncoder(**kwargs)
    else:
        raise ValueError(f"Unknown vision encoder: {name}")
