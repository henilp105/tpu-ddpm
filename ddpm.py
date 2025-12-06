"""
Denoising Diffusion Probabilistic Models (DDPM)
Implementation of the core diffusion process from the paper:
"Denoising Diffusion Probabilistic Models" by Ho et al. (2020)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional


class DiffusionProcess:
    """
    Implements the forward and reverse diffusion processes.
    
    Forward process (fixed): q(x_t | x_{t-1}) gradually adds Gaussian noise
    Reverse process (learned): p_theta(x_{t-1} | x_t) removes noise
    """
    
    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize the diffusion process.
        
        Args:
            timesteps: Number of diffusion steps T
            beta_start: Starting value of beta (variance schedule)
            beta_end: Ending value of beta
            beta_schedule: Type of noise schedule ('linear', 'cosine', 'quadratic')
            device: Device to run on
        """
        self.timesteps = timesteps
        self.device = device
        
        # Create beta schedule
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        elif beta_schedule == "cosine":
            self.betas = self._cosine_beta_schedule(timesteps)
        elif beta_schedule == "quadratic":
            self.betas = torch.linspace(beta_start**0.5, beta_end**0.5, timesteps, device=device) ** 2
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")
        
        # Pre-compute useful values (from paper equations)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), self.alphas_cumprod[:-1]])
        
        # Calculations for diffusion q(x_t | x_0) - Equation 4
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0) - Equation 6 and 7
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1:2], self.posterior_variance[1:]])
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )
        
        # Calculations for reverse process mean - simplified objective (Algorithm 1)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1.0)
    
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        """
        Cosine schedule as proposed in https://arxiv.org/abs/2102.09672
        """
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, device=self.device)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def q_sample(
        self, 
        x_start: torch.Tensor, 
        t: torch.Tensor, 
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward diffusion process: q(x_t | x_0)
        Sample from q(x_t | x_0) using the reparameterization trick.
        This is Equation 4 from the paper.
        
        Args:
            x_start: Initial data x_0
            t: Timestep(s) to sample at
            noise: Optional pre-generated noise
            
        Returns:
            Noisy samples x_t
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def q_posterior_mean_variance(
        self, 
        x_start: torch.Tensor, 
        x_t: torch.Tensor, 
        t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the mean and variance of the posterior q(x_{t-1} | x_t, x_0).
        This is Equation 6 and 7 from the paper.
        
        Args:
            x_start: x_0
            x_t: x_t
            t: Timestep
            
        Returns:
            Tuple of (posterior_mean, posterior_variance, posterior_log_variance)
        """
        posterior_mean = (
            self._extract(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = self._extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = self._extract(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped
    
    def predict_start_from_noise(
        self, 
        x_t: torch.Tensor, 
        t: torch.Tensor, 
        noise: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict x_0 from x_t and predicted noise.
        This rearranges Equation 4 to solve for x_0.
        
        Args:
            x_t: Noisy sample at timestep t
            t: Timestep
            noise: Predicted noise
            
        Returns:
            Predicted x_0
        """
        sqrt_recip_alphas_cumprod = self._extract(
            torch.sqrt(1.0 / self.alphas_cumprod), t, x_t.shape
        )
        sqrt_recipm1_alphas_cumprod = self._extract(
            self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
        )
        return sqrt_recip_alphas_cumprod * x_t - sqrt_recipm1_alphas_cumprod * noise
    
    def p_mean_variance(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute the mean and variance for the reverse process p_theta(x_{t-1} | x_t).
        This implements Algorithm 2 (Sampling) from the paper.
        
        Args:
            model: Noise prediction model
            x_t: Current noisy sample
            t: Current timestep
            clip_denoised: Whether to clip predicted x_0 to [-1, 1]
            
        Returns:
            Tuple of (model_mean, posterior_variance, posterior_log_variance)
        """
        # Predict noise using the model
        predicted_noise = model(x_t, t)
        
        # Predict x_0
        x_recon = self.predict_start_from_noise(x_t, t, predicted_noise)
        
        if clip_denoised:
            x_recon = torch.clamp(x_recon, -1.0, 1.0)
        
        # Get posterior mean and variance
        model_mean, posterior_variance, posterior_log_variance = self.q_posterior_mean_variance(
            x_start=x_recon, x_t=x_t, t=t
        )
        
        return model_mean, posterior_variance, posterior_log_variance
    
    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        clip_denoised: bool = True
    ) -> torch.Tensor:
        """
        Sample x_{t-1} from p_theta(x_{t-1} | x_t) - one step of reverse diffusion.
        This implements one step of Algorithm 2 from the paper.
        
        Args:
            model: Noise prediction model
            x_t: Current sample
            t: Current timestep
            clip_denoised: Whether to clip predictions
            
        Returns:
            Sample x_{t-1}
        """
        model_mean, _, model_log_variance = self.p_mean_variance(
            model, x_t, t, clip_denoised=clip_denoised
        )
        
        noise = torch.randn_like(x_t)
        # No noise when t == 0
        nonzero_mask = ((t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1))))
        
        return model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise
    
    @torch.no_grad()
    def p_sample_loop(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Generate samples from the model by running the full reverse process.
        This implements Algorithm 2 from the paper.
        
        Args:
            model: Trained noise prediction model
            shape: Shape of samples to generate
            noise: Optional initial noise (otherwise samples from N(0, I))
            
        Returns:
            Generated samples
        """
        batch_size = shape[0]
        
        # Start from pure noise
        if noise is None:
            img = torch.randn(shape, device=self.device)
        else:
            img = noise
        
        imgs = []
        
        # Iteratively denoise
        for i in reversed(range(0, self.timesteps)):
            t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
            img = self.p_sample(model, img, t)
            imgs.append(img.cpu())
        
        return img
    
    def _extract(
        self, 
        a: torch.Tensor, 
        t: torch.Tensor, 
        x_shape: Tuple[int, ...]
    ) -> torch.Tensor:
        """
        Extract values from a at indices t and reshape for broadcasting.
        
        Args:
            a: Source tensor (1D)
            t: Indices
            x_shape: Shape to broadcast to
            
        Returns:
            Extracted and reshaped values
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t.cpu()).to(self.device)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    
    def training_losses(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute the training loss (simplified objective from the paper).
        This is the L_simple from Equation 14.
        
        Args:
            model: Noise prediction model
            x_start: Clean images x_0
            t: Timesteps
            noise: Optional noise (otherwise sampled)
            
        Returns:
            MSE loss between predicted and actual noise
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        # Get noisy images at timestep t
        x_noisy = self.q_sample(x_start, t, noise)
        
        # Predict noise
        predicted_noise = model(x_noisy, t)
        
        # Simple MSE loss (L_simple from paper)
        loss = torch.nn.functional.mse_loss(noise, predicted_noise)
        
        return loss
