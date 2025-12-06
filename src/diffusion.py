import torch
from torch import nn
from typing import Tuple


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps)


def prepare_noise_schedule(timesteps: int) -> dict:
    betas = linear_beta_schedule(timesteps)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]], dim=0)

    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
    posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "alphas_cumprod_prev": alphas_cumprod_prev,
        "sqrt_alphas_cumprod": sqrt_alphas_cumprod,
        "sqrt_one_minus_alphas_cumprod": sqrt_one_minus_alphas_cumprod,
        "posterior_variance": posterior_variance,
    }


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
    # Gather timestep-conditioned scalars then reshape to broadcast.
    out = a.gather(-1, t)
    return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


def q_sample(x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, sqrt_alphas_cumprod: torch.Tensor, sqrt_one_minus_alphas_cumprod: torch.Tensor) -> torch.Tensor:
    return extract(sqrt_alphas_cumprod, t, x_start.shape) * x_start + extract(sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise


def predict_start_from_noise(x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, sqrt_recip_alphas_cumprod: torch.Tensor, sqrt_recipm1_alphas_cumprod: torch.Tensor) -> torch.Tensor:
    return extract(sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - extract(sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise


def p_sample(model: nn.Module, x: torch.Tensor, t: torch.Tensor, schedule: dict) -> torch.Tensor:
    betas = schedule["betas"]
    alphas = schedule["alphas"]
    alphas_cumprod = schedule["alphas_cumprod"]
    alphas_cumprod_prev = schedule["alphas_cumprod_prev"]
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)

    eps_theta = model(x, t)
    model_mean = extract(sqrt_recip_alphas, t, x.shape) * (x - extract(betas / torch.sqrt(1.0 - alphas_cumprod), t, x.shape) * eps_theta)

    noise = torch.randn_like(x)
    # Use the posterior variance as fixed sampling noise.
    variance = extract(schedule["posterior_variance"], t, x.shape)
    nonzero_mask = (t != 0).float().reshape(x.shape[0], *((1,) * (len(x.shape) - 1)))
    return model_mean + nonzero_mask * torch.sqrt(variance) * noise


def p_sample_loop(model: nn.Module, shape: Tuple[int, ...], schedule: dict, device: torch.device) -> torch.Tensor:
    b = shape[0]
    img = torch.randn(shape, device=device)
    timesteps = schedule["betas"].shape[0]
    for i in reversed(range(timesteps)):
        t = torch.full((b,), i, device=device, dtype=torch.long)
        img = p_sample(model, img, t, schedule)
    return img
