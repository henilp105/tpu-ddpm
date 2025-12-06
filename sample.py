"""
Sampling script for DDPM
Generate images using a trained DDPM model.
"""

import torch
from torchvision.utils import save_image, make_grid
import os
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt

from ddpm import DiffusionProcess
from model import create_model
from utils import load_checkpoint


@torch.no_grad()
def generate_samples(
    model: torch.nn.Module,
    diffusion: DiffusionProcess,
    num_samples: int,
    device: str,
    batch_size: int = 64,
    show_progress: bool = True
) -> torch.Tensor:
    """
    Generate samples using the trained DDPM model.
    Implements Algorithm 2 (Sampling) from the paper.
    
    Args:
        model: Trained UNet model
        diffusion: Diffusion process
        num_samples: Total number of samples to generate
        device: Device to use
        batch_size: Batch size for generation
        show_progress: Whether to show progress bar
        
    Returns:
        Generated samples as tensor
    """
    model.eval()
    
    all_samples = []
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    iterator = tqdm(range(num_batches), desc="Generating samples") if show_progress else range(num_batches)
    
    for i in iterator:
        # Calculate batch size for this iteration
        current_batch_size = min(batch_size, num_samples - i * batch_size)
        
        # Generate batch of samples
        samples = diffusion.p_sample_loop(
            model,
            shape=(current_batch_size, 3, 32, 32)  # Adjust based on your model
        )
        
        all_samples.append(samples.cpu())
    
    # Concatenate all samples
    all_samples = torch.cat(all_samples, dim=0)[:num_samples]
    
    return all_samples


@torch.no_grad()
def generate_interpolation(
    model: torch.nn.Module,
    diffusion: DiffusionProcess,
    num_steps: int,
    device: str
) -> torch.Tensor:
    """
    Generate interpolation between two random samples.
    
    Args:
        model: Trained model
        diffusion: Diffusion process
        num_steps: Number of interpolation steps
        device: Device
        
    Returns:
        Interpolated samples
    """
    model.eval()
    
    # Generate two random noise vectors
    noise1 = torch.randn(1, 3, 32, 32, device=device)
    noise2 = torch.randn(1, 3, 32, 32, device=device)
    
    interpolated_samples = []
    
    for alpha in torch.linspace(0, 1, num_steps):
        # Spherical linear interpolation (slerp)
        # For simplicity, using linear interpolation here
        noise = alpha * noise2 + (1 - alpha) * noise1
        
        # Generate sample from interpolated noise
        sample = diffusion.p_sample_loop(model, shape=(1, 3, 32, 32), noise=noise)
        interpolated_samples.append(sample.cpu())
    
    return torch.cat(interpolated_samples, dim=0)


@torch.no_grad()
def visualize_diffusion_process(
    model: torch.nn.Module,
    diffusion: DiffusionProcess,
    device: str,
    save_path: str = None
):
    """
    Visualize the reverse diffusion process step by step.
    
    Args:
        model: Trained model
        diffusion: Diffusion process
        device: Device
        save_path: Path to save visualization
    """
    model.eval()
    
    # Start from pure noise
    img = torch.randn(1, 3, 32, 32, device=device)
    
    # Store intermediate steps
    steps_to_save = [0, 50, 100, 200, 300, 400, 500, 600, 700, 800, 900, 999]
    saved_imgs = []
    
    for i in reversed(range(diffusion.timesteps)):
        t = torch.full((1,), i, device=device, dtype=torch.long)
        img = diffusion.p_sample(model, img, t)
        
        if i in steps_to_save:
            saved_imgs.append(img.cpu())
    
    # Reverse the list so it goes from noise to image
    saved_imgs = list(reversed(saved_imgs))
    
    # Create grid
    grid = make_grid(torch.cat(saved_imgs, dim=0), nrow=len(saved_imgs))
    
    # Normalize to [0, 1]
    grid = (grid + 1) / 2
    grid = torch.clamp(grid, 0, 1)
    
    if save_path:
        save_image(grid, save_path)
        print(f"Saved diffusion process visualization to {save_path}")
    
    return grid


def main():
    parser = argparse.ArgumentParser(description="Generate samples from trained DDPM")
    
    # Model arguments
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--image_size", type=int, default=32,
                        help="Image size")
    parser.add_argument("--base_channels", type=int, default=128,
                        help="Base channel count in UNet")
    
    # Diffusion arguments
    parser.add_argument("--timesteps", type=int, default=1000,
                        help="Number of diffusion timesteps")
    parser.add_argument("--beta_schedule", type=str, default="linear",
                        choices=["linear", "cosine", "quadratic"],
                        help="Beta schedule type")
    
    # Sampling arguments
    parser.add_argument("--num_samples", type=int, default=64,
                        help="Number of samples to generate")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for generation")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                        help="Directory to save generated samples")
    
    # Visualization options
    parser.add_argument("--visualize_process", action="store_true",
                        help="Visualize the diffusion process")
    parser.add_argument("--interpolation", action="store_true",
                        help="Generate interpolation between samples")
    parser.add_argument("--interpolation_steps", type=int, default=10,
                        help="Number of interpolation steps")
    
    # Device
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use")
    
    # EMA
    parser.add_argument("--use_ema", action="store_true",
                        help="Use EMA model weights")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("Generating Samples from DDPM")
    print("=" * 50)
    print(f"Device: {args.device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Number of samples: {args.num_samples}")
    print("=" * 50)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create model
    model = create_model(
        image_size=args.image_size,
        image_channels=3,
        base_channels=args.base_channels
    ).to(args.device)
    
    # Load checkpoint
    from utils import EMA
    ema = EMA(model) if args.use_ema else None
    load_checkpoint(args.checkpoint, model, ema=ema)
    
    # Use EMA model if requested
    if args.use_ema and ema is not None:
        model = ema.ema_model
    
    print("Model loaded successfully!")
    
    # Create diffusion process
    diffusion = DiffusionProcess(
        timesteps=args.timesteps,
        beta_schedule=args.beta_schedule,
        device=args.device
    )
    
    # Generate samples
    print("\nGenerating samples...")
    samples = generate_samples(
        model=model,
        diffusion=diffusion,
        num_samples=args.num_samples,
        device=args.device,
        batch_size=args.batch_size
    )
    
    # Normalize to [0, 1]
    samples = (samples + 1) / 2
    samples = torch.clamp(samples, 0, 1)
    
    # Save grid
    grid_path = os.path.join(args.output_dir, "generated_samples.png")
    save_image(samples, grid_path, nrow=8)
    print(f"Saved sample grid to {grid_path}")
    
    # Save individual samples
    samples_dir = os.path.join(args.output_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    for i, sample in enumerate(samples):
        save_image(sample, os.path.join(samples_dir, f"sample_{i:04d}.png"))
    print(f"Saved {len(samples)} individual samples to {samples_dir}")
    
    # Visualize diffusion process
    if args.visualize_process:
        print("\nVisualizing diffusion process...")
        process_path = os.path.join(args.output_dir, "diffusion_process.png")
        visualize_diffusion_process(
            model=model,
            diffusion=diffusion,
            device=args.device,
            save_path=process_path
        )
    
    # Generate interpolation
    if args.interpolation:
        print("\nGenerating interpolation...")
        interp_samples = generate_interpolation(
            model=model,
            diffusion=diffusion,
            num_steps=args.interpolation_steps,
            device=args.device
        )
        
        # Normalize
        interp_samples = (interp_samples + 1) / 2
        interp_samples = torch.clamp(interp_samples, 0, 1)
        
        # Save
        interp_path = os.path.join(args.output_dir, "interpolation.png")
        save_image(interp_samples, interp_path, nrow=args.interpolation_steps)
        print(f"Saved interpolation to {interp_path}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
