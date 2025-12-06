"""
UNet Model Architecture for DDPM
Implementation of the UNet architecture used in the DDPM paper.
Based on the architecture described in the paper with time embeddings.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Optional


class SinusoidalPositionEmbeddings(nn.Module):
    """
    Sinusoidal position embeddings for timesteps.
    Similar to the positional encoding used in Transformers.
    """
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Block(nn.Module):
    """
    Basic convolutional block with GroupNorm and activation.
    """
    
    def __init__(self, in_channels: int, out_channels: int, groups: int = 8):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.act = nn.SiLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class ResnetBlock(nn.Module):
    """
    Residual block with time embedding injection.
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        time_emb_dim: int,
        groups: int = 8
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        self.block1 = Block(in_channels, out_channels, groups=groups)
        self.block2 = Block(out_channels, out_channels, groups=groups)
        
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()
    
    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        
        # Add time embedding
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]
        
        h = self.block2(h)
        
        return h + self.residual_conv(x)


class AttentionBlock(nn.Module):
    """
    Self-attention block for the UNet.
    """
    
    def __init__(self, channels: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        
        # Normalize
        residual = x
        x = self.norm(x)
        
        # QKV projection
        qkv = self.qkv(x)
        qkv = qkv.reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        
        # Attention
        attn = torch.einsum('bhci,bhcj->bhij', q, k) * (c // self.num_heads) ** -0.5
        attn = F.softmax(attn, dim=-1)
        
        # Apply attention to values
        out = torch.einsum('bhij,bhcj->bhci', attn, v)
        out = out.reshape(b, c, h, w)
        
        # Project
        out = self.proj(out)
        
        return out + residual


class Downsample(nn.Module):
    """Downsampling layer."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """Upsampling layer."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """
    UNet model for noise prediction in DDPM.
    
    This architecture follows the paper's description:
    - Residual blocks with time embeddings
    - Attention at specific resolutions
    - Downsampling and upsampling with skip connections
    """
    
    def __init__(
        self,
        image_channels: int = 3,
        base_channels: int = 128,
        channel_multipliers: List[int] = [1, 2, 2, 2],
        num_res_blocks: int = 2,
        attention_resolutions: List[int] = [16, 8],
        dropout: float = 0.1,
        time_emb_dim: Optional[int] = None
    ):
        super().__init__()
        
        self.image_channels = image_channels
        self.base_channels = base_channels
        
        # Time embedding
        if time_emb_dim is None:
            time_emb_dim = base_channels * 4
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(base_channels),
            nn.Linear(base_channels, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim)
        )
        
        # Initial convolution
        self.conv_in = nn.Conv2d(image_channels, base_channels, kernel_size=3, padding=1)
        
        # Downsampling
        self.down_blocks = nn.ModuleList()
        channels = [base_channels]
        now_channels = base_channels
        
        for i, mult in enumerate(channel_multipliers):
            out_channels = base_channels * mult
            
            for _ in range(num_res_blocks):
                self.down_blocks.append(
                    ResnetBlock(now_channels, out_channels, time_emb_dim)
                )
                now_channels = out_channels
                channels.append(now_channels)
                
                # Add attention if at specified resolution
                # This is a simplified check; in practice, track resolution
                if i >= len(channel_multipliers) - len(attention_resolutions):
                    self.down_blocks.append(AttentionBlock(now_channels))
                    channels.append(now_channels)
            
            # Downsample (except for last block)
            if i != len(channel_multipliers) - 1:
                self.down_blocks.append(Downsample(now_channels))
                channels.append(now_channels)
        
        # Middle
        self.middle_block1 = ResnetBlock(now_channels, now_channels, time_emb_dim)
        self.middle_attn = AttentionBlock(now_channels)
        self.middle_block2 = ResnetBlock(now_channels, now_channels, time_emb_dim)
        
        # Upsampling
        self.up_blocks = nn.ModuleList()
        
        for i, mult in enumerate(reversed(channel_multipliers)):
            out_channels = base_channels * mult
            
            for j in range(num_res_blocks + 1):
                # Skip connection from encoder
                skip_channels = channels.pop()
                
                self.up_blocks.append(
                    ResnetBlock(now_channels + skip_channels, out_channels, time_emb_dim)
                )
                now_channels = out_channels
                
                # Add attention if at specified resolution
                if i <= len(attention_resolutions) - 1:
                    self.up_blocks.append(AttentionBlock(now_channels))
            
            # Upsample (except for last block)
            if i != len(channel_multipliers) - 1:
                self.up_blocks.append(Upsample(now_channels))
        
        # Final output
        self.out_norm = nn.GroupNorm(8, now_channels)
        self.out_conv = nn.Conv2d(now_channels, image_channels, kernel_size=3, padding=1)
    
    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the UNet.
        
        Args:
            x: Input tensor [B, C, H, W]
            time: Timestep tensor [B]
            
        Returns:
            Predicted noise [B, C, H, W]
        """
        # Time embedding
        t_emb = self.time_mlp(time)
        
        # Initial convolution
        x = self.conv_in(x)
        
        # Store skip connections
        skips = [x]
        
        # Downsampling
        for block in self.down_blocks:
            if isinstance(block, ResnetBlock):
                x = block(x, t_emb)
            else:
                x = block(x)
            skips.append(x)
        
        # Middle
        x = self.middle_block1(x, t_emb)
        x = self.middle_attn(x)
        x = self.middle_block2(x, t_emb)
        
        # Upsampling
        for block in self.up_blocks:
            if isinstance(block, ResnetBlock):
                skip = skips.pop()
                x = torch.cat([x, skip], dim=1)
                x = block(x, t_emb)
            else:
                x = block(x)
        
        # Final output
        x = self.out_norm(x)
        x = F.silu(x)
        x = self.out_conv(x)
        
        return x


def create_model(
    image_size: int = 32,
    image_channels: int = 3,
    base_channels: int = 128
) -> UNet:
    """
    Factory function to create a UNet model with appropriate settings.
    
    Args:
        image_size: Size of input images
        image_channels: Number of channels in input
        base_channels: Base channel count
        
    Returns:
        UNet model
    """
    if image_size == 32:
        channel_multipliers = [1, 2, 2, 2]
        attention_resolutions = [16, 8]
    elif image_size == 64:
        channel_multipliers = [1, 2, 3, 4]
        attention_resolutions = [32, 16, 8]
    elif image_size == 128:
        channel_multipliers = [1, 1, 2, 2, 4, 4]
        attention_resolutions = [32, 16, 8]
    elif image_size == 256:
        channel_multipliers = [1, 1, 2, 2, 4, 4]
        attention_resolutions = [32, 16, 8]
    else:
        # Default configuration
        channel_multipliers = [1, 2, 2, 2]
        attention_resolutions = [16, 8]
    
    return UNet(
        image_channels=image_channels,
        base_channels=base_channels,
        channel_multipliers=channel_multipliers,
        attention_resolutions=attention_resolutions,
        num_res_blocks=2
    )
