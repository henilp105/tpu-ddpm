"""
Training script for DDPM
Implements the training algorithm from the DDPM paper (Algorithm 1).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os
from tqdm import tqdm
import argparse

from ddpm import DiffusionProcess
from model import create_model
from utils import get_optimizer, EMA, save_checkpoint, load_checkpoint


def train(
    model: nn.Module,
    diffusion: DiffusionProcess,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch: int,
    ema: EMA = None,
    log_interval: int = 100
) -> float:
    """
    Train the model for one epoch.
    Implements Algorithm 1 (Training) from the DDPM paper.
    
    Args:
        model: UNet model
        diffusion: Diffusion process
        dataloader: Training data loader
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        ema: Exponential moving average model (optional)
        log_interval: How often to log
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, (images, _) in enumerate(pbar):
        images = images.to(device)
        batch_size = images.shape[0]
        
        # Algorithm 1: Sample random timesteps
        t = torch.randint(0, diffusion.timesteps, (batch_size,), device=device).long()
        
        # Algorithm 1: Sample noise
        noise = torch.randn_like(images)
        
        # Algorithm 1: Compute loss
        loss = diffusion.training_losses(model, images, t, noise)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping (helps with stability)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        
        # Update EMA model
        if ema is not None:
            ema.update(model)
        
        total_loss += loss.item()
        
        # Logging
        if batch_idx % log_interval == 0:
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss


@torch.no_grad()
def sample_and_save(
    model: nn.Module,
    diffusion: DiffusionProcess,
    epoch: int,
    device: str,
    num_samples: int = 64,
    save_dir: str = "samples"
):
    """
    Generate and save samples from the model.
    
    Args:
        model: Trained model
        diffusion: Diffusion process
        epoch: Current epoch
        device: Device
        num_samples: Number of samples to generate
        save_dir: Directory to save samples
    """
    model.eval()
    
    # Generate samples
    samples = diffusion.p_sample_loop(
        model,
        shape=(num_samples, 3, 32, 32)  # Adjust based on your dataset
    )
    
    # Normalize to [0, 1] for saving
    samples = (samples + 1) / 2
    samples = torch.clamp(samples, 0, 1)
    
    # Save grid of images
    os.makedirs(save_dir, exist_ok=True)
    save_image(samples, os.path.join(save_dir, f"sample_epoch_{epoch}.png"), nrow=8)


def get_dataloader(
    dataset_name: str = "cifar10",
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    image_size: int = 32
) -> DataLoader:
    """
    Create a dataloader for training.
    
    Args:
        dataset_name: Name of dataset ('cifar10', 'mnist', 'celeba')
        data_dir: Directory to store/load data
        batch_size: Batch size
        num_workers: Number of data loading workers
        image_size: Size to resize images to
        
    Returns:
        DataLoader
    """
    # Transform: resize, convert to tensor, normalize to [-1, 1]
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])  # Normalize to [-1, 1]
    ])
    
    # Load dataset
    if dataset_name.lower() == "cifar10":
        dataset = datasets.CIFAR10(
            root=data_dir,
            train=True,
            download=True,
            transform=transform
        )
    elif dataset_name.lower() == "mnist":
        # For MNIST, we need to convert grayscale to RGB
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # Convert to 3 channels
            transforms.Normalize([0.5], [0.5])
        ])
        dataset = datasets.MNIST(
            root=data_dir,
            train=True,
            download=True,
            transform=transform
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    return dataloader


def main():
    parser = argparse.ArgumentParser(description="Train DDPM")
    
    # Dataset arguments
    parser.add_argument("--dataset", type=str, default="cifar10", 
                        help="Dataset name (cifar10, mnist)")
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Directory for data")
    parser.add_argument("--image_size", type=int, default=32,
                        help="Image size")
    
    # Model arguments
    parser.add_argument("--base_channels", type=int, default=128,
                        help="Base channel count in UNet")
    
    # Diffusion arguments
    parser.add_argument("--timesteps", type=int, default=1000,
                        help="Number of diffusion timesteps")
    parser.add_argument("--beta_schedule", type=str, default="linear",
                        choices=["linear", "cosine", "quadratic"],
                        help="Beta schedule type")
    
    # Training arguments
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of data loading workers")
    
    # EMA arguments
    parser.add_argument("--use_ema", action="store_true",
                        help="Use exponential moving average")
    parser.add_argument("--ema_decay", type=float, default=0.9999,
                        help="EMA decay rate")
    
    # Checkpointing
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints",
                        help="Directory to save checkpoints")
    parser.add_argument("--sample_dir", type=str, default="./samples",
                        help="Directory to save samples")
    parser.add_argument("--save_interval", type=int, default=10,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--sample_interval", type=int, default=5,
                        help="Generate samples every N epochs")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    
    # Device
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use")
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("Training DDPM")
    print("=" * 50)
    print(f"Device: {args.device}")
    print(f"Dataset: {args.dataset}")
    print(f"Image size: {args.image_size}")
    print(f"Timesteps: {args.timesteps}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print("=" * 50)
    
    # Create directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)
    
    # Create dataloader
    dataloader = get_dataloader(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size
    )
    
    # Create model
    model = create_model(
        image_size=args.image_size,
        image_channels=3,
        base_channels=args.base_channels
    ).to(args.device)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    
    # Create diffusion process
    diffusion = DiffusionProcess(
        timesteps=args.timesteps,
        beta_schedule=args.beta_schedule,
        device=args.device
    )
    
    # Create optimizer
    optimizer = get_optimizer(model, lr=args.lr)
    
    # Create EMA
    ema = None
    if args.use_ema:
        ema = EMA(model, decay=args.ema_decay)
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        start_epoch = load_checkpoint(args.resume, model, optimizer, ema)
        print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    print("\nStarting training...")
    for epoch in range(start_epoch, args.epochs):
        # Train for one epoch
        avg_loss = train(
            model=model,
            diffusion=diffusion,
            dataloader=dataloader,
            optimizer=optimizer,
            device=args.device,
            epoch=epoch,
            ema=ema
        )
        
        print(f"Epoch {epoch}: Average Loss = {avg_loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % args.save_interval == 0:
            checkpoint_path = os.path.join(
                args.checkpoint_dir, 
                f"checkpoint_epoch_{epoch}.pt"
            )
            save_checkpoint(checkpoint_path, model, optimizer, epoch, ema)
            print(f"Saved checkpoint to {checkpoint_path}")
        
        # Generate samples
        if (epoch + 1) % args.sample_interval == 0:
            # Use EMA model for sampling if available
            sample_model = ema.ema_model if ema is not None else model
            sample_and_save(
                model=sample_model,
                diffusion=diffusion,
                epoch=epoch,
                device=args.device,
                save_dir=args.sample_dir
            )
            print(f"Generated samples for epoch {epoch}")
    
    # Final checkpoint
    final_path = os.path.join(args.checkpoint_dir, "final_model.pt")
    save_checkpoint(final_path, model, optimizer, args.epochs - 1, ema)
    print(f"\nTraining complete! Final model saved to {final_path}")


if __name__ == "__main__":
    main()
