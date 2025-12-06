"""
Utility functions for DDPM training and sampling.
"""

import torch
import torch.nn as nn
import copy
import os
from typing import Optional


class EMA:
    """
    Exponential Moving Average of model parameters.
    Helps with stability and quality of generated samples.
    """
    
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        """
        Args:
            model: Model to track
            decay: EMA decay rate
        """
        self.decay = decay
        self.model = model
        self.ema_model = copy.deepcopy(model).eval()
        
        # Disable gradients for EMA model
        for param in self.ema_model.parameters():
            param.requires_grad = False
    
    def update(self, model: nn.Module):
        """Update EMA parameters."""
        with torch.no_grad():
            for ema_param, model_param in zip(self.ema_model.parameters(), model.parameters()):
                ema_param.data.mul_(self.decay).add_(model_param.data, alpha=1 - self.decay)
    
    def state_dict(self):
        """Get state dict of EMA model."""
        return self.ema_model.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load state dict into EMA model."""
        self.ema_model.load_state_dict(state_dict)


def get_optimizer(model: nn.Module, lr: float = 2e-4) -> torch.optim.Optimizer:
    """
    Create Adam optimizer with settings from the paper.
    
    Args:
        model: Model to optimize
        lr: Learning rate
        
    Returns:
        Optimizer
    """
    return torch.optim.Adam(model.parameters(), lr=lr)


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    ema: Optional[EMA] = None
):
    """
    Save model checkpoint.
    
    Args:
        path: Path to save checkpoint
        model: Model to save
        optimizer: Optimizer to save (optional)
        epoch: Current epoch (optional)
        ema: EMA model to save (optional)
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    
    if ema is not None:
        checkpoint['ema_state_dict'] = ema.state_dict()
    
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    ema: Optional[EMA] = None
) -> int:
    """
    Load model checkpoint.
    
    Args:
        path: Path to checkpoint
        model: Model to load into
        optimizer: Optimizer to load into (optional)
        ema: EMA model to load into (optional)
        
    Returns:
        Epoch number from checkpoint (0 if not available)
    """
    checkpoint = torch.load(path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if ema is not None and 'ema_state_dict' in checkpoint:
        ema.load_state_dict(checkpoint['ema_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    
    return epoch


def count_parameters(model: nn.Module) -> int:
    """
    Count the number of trainable parameters in a model.
    
    Args:
        model: Model to count parameters for
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def normalize_to_neg_one_to_one(img: torch.Tensor) -> torch.Tensor:
    """
    Normalize image from [0, 1] to [-1, 1].
    
    Args:
        img: Image tensor in [0, 1]
        
    Returns:
        Image tensor in [-1, 1]
    """
    return img * 2 - 1


def unnormalize_to_zero_to_one(img: torch.Tensor) -> torch.Tensor:
    """
    Unnormalize image from [-1, 1] to [0, 1].
    
    Args:
        img: Image tensor in [-1, 1]
        
    Returns:
        Image tensor in [0, 1]
    """
    return (img + 1) * 0.5


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
    """
    Extract values from a at indices t and reshape for broadcasting.
    
    Args:
        a: Source tensor
        t: Indices
        x_shape: Target shape
        
    Returns:
        Extracted values
    """
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def linear_beta_schedule(timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    """
    Linear beta schedule.
    
    Args:
        timesteps: Number of timesteps
        beta_start: Starting beta value
        beta_end: Ending beta value
        
    Returns:
        Beta schedule tensor
    """
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine beta schedule as proposed in https://arxiv.org/abs/2102.09672
    
    Args:
        timesteps: Number of timesteps
        s: Small offset to prevent beta from being too small near t=0
        
    Returns:
        Beta schedule tensor
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


def quadratic_beta_schedule(timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    """
    Quadratic beta schedule.
    
    Args:
        timesteps: Number of timesteps
        beta_start: Starting beta value
        beta_end: Ending beta value
        
    Returns:
        Beta schedule tensor
    """
    return torch.linspace(beta_start**0.5, beta_end**0.5, timesteps) ** 2


def create_output_dirs(base_dir: str = "."):
    """
    Create necessary output directories.
    
    Args:
        base_dir: Base directory
    """
    dirs = [
        os.path.join(base_dir, "checkpoints"),
        os.path.join(base_dir, "samples"),
        os.path.join(base_dir, "outputs"),
        os.path.join(base_dir, "data")
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)


def get_device(prefer_cuda: bool = True) -> str:
    """
    Get the best available device.
    
    Args:
        prefer_cuda: Whether to prefer CUDA if available
        
    Returns:
        Device string ('cuda' or 'cpu')
    """
    if prefer_cuda and torch.cuda.is_available():
        return 'cuda'
    return 'cpu'


def num_to_groups(num: int, divisor: int) -> list:
    """
    Divide a number into groups.
    
    Args:
        num: Number to divide
        divisor: Divisor
        
    Returns:
        List of group sizes
    """
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr
