"""
Configuration file for DDPM
Contains default hyperparameters and settings.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class DiffusionConfig:
    """Configuration for the diffusion process."""
    
    # Diffusion parameters
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    beta_schedule: str = "linear"  # 'linear', 'cosine', 'quadratic'
    
    # Model architecture
    image_size: int = 32
    image_channels: int = 3
    base_channels: int = 128
    channel_multipliers: List[int] = None
    num_res_blocks: int = 2
    attention_resolutions: List[int] = None
    dropout: float = 0.1
    
    # Training parameters
    batch_size: int = 128
    num_epochs: int = 100
    learning_rate: float = 2e-4
    num_workers: int = 4
    
    # EMA parameters
    use_ema: bool = True
    ema_decay: float = 0.9999
    
    # Checkpointing
    save_interval: int = 10
    sample_interval: int = 5
    
    # Dataset
    dataset_name: str = "cifar10"
    data_dir: str = "./data"
    
    # Paths
    checkpoint_dir: str = "./checkpoints"
    sample_dir: str = "./samples"
    output_dir: str = "./outputs"
    
    # Device
    device: str = "cuda"  # Will be auto-detected
    
    def __post_init__(self):
        """Set default values for architecture based on image_size."""
        if self.channel_multipliers is None:
            if self.image_size == 32:
                self.channel_multipliers = [1, 2, 2, 2]
            elif self.image_size == 64:
                self.channel_multipliers = [1, 2, 3, 4]
            elif self.image_size >= 128:
                self.channel_multipliers = [1, 1, 2, 2, 4, 4]
            else:
                self.channel_multipliers = [1, 2, 2, 2]
        
        if self.attention_resolutions is None:
            if self.image_size == 32:
                self.attention_resolutions = [16, 8]
            elif self.image_size >= 64:
                self.attention_resolutions = [32, 16, 8]
            else:
                self.attention_resolutions = [16, 8]


# Preset configurations for common use cases

CIFAR10_CONFIG = DiffusionConfig(
    image_size=32,
    image_channels=3,
    base_channels=128,
    dataset_name="cifar10",
    batch_size=128,
    num_epochs=100,
    timesteps=1000,
    beta_schedule="linear"
)

MNIST_CONFIG = DiffusionConfig(
    image_size=28,
    image_channels=1,  # Note: will be converted to 3 in dataloader
    base_channels=64,
    dataset_name="mnist",
    batch_size=128,
    num_epochs=50,
    timesteps=1000,
    beta_schedule="linear"
)

CELEBA_64_CONFIG = DiffusionConfig(
    image_size=64,
    image_channels=3,
    base_channels=128,
    dataset_name="celeba",
    batch_size=64,
    num_epochs=200,
    timesteps=1000,
    beta_schedule="cosine"
)

IMAGENET_64_CONFIG = DiffusionConfig(
    image_size=64,
    image_channels=3,
    base_channels=128,
    dataset_name="imagenet",
    batch_size=64,
    num_epochs=300,
    timesteps=1000,
    beta_schedule="cosine"
)


def get_config(name: str = "cifar10") -> DiffusionConfig:
    """
    Get a preset configuration by name.
    
    Args:
        name: Configuration name ('cifar10', 'mnist', 'celeba64', 'imagenet64')
        
    Returns:
        DiffusionConfig object
    """
    configs = {
        "cifar10": CIFAR10_CONFIG,
        "mnist": MNIST_CONFIG,
        "celeba64": CELEBA_64_CONFIG,
        "celeba": CELEBA_64_CONFIG,
        "imagenet64": IMAGENET_64_CONFIG,
        "imagenet": IMAGENET_64_CONFIG
    }
    
    name_lower = name.lower()
    if name_lower in configs:
        return configs[name_lower]
    else:
        print(f"Warning: Unknown config '{name}', returning default CIFAR-10 config")
        return CIFAR10_CONFIG
