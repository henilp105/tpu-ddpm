"""
Quick start example for training and sampling with DDPM.
This demonstrates the basic usage of the implementation.
"""

import torch
from ddpm import DiffusionProcess
from model import create_model
from config import get_config, DiffusionConfig

# Example 1: Create a simple diffusion process
def example_diffusion_process():
    """Demonstrate the diffusion process."""
    print("=" * 50)
    print("Example 1: Diffusion Process")
    print("=" * 50)
    
    # Initialize diffusion
    diffusion = DiffusionProcess(
        timesteps=1000,
        beta_schedule="linear",
        device="cpu"
    )
    
    # Create a random image
    x_0 = torch.randn(1, 3, 32, 32)
    
    # Forward diffusion: add noise at timestep 500
    t = torch.tensor([500])
    x_noisy = diffusion.q_sample(x_0, t)
    
    print(f"Original image shape: {x_0.shape}")
    print(f"Noisy image at t=500: {x_noisy.shape}")
    print("✓ Forward diffusion works!\n")


# Example 2: Create and inspect the model
def example_model():
    """Demonstrate model creation."""
    print("=" * 50)
    print("Example 2: UNet Model")
    print("=" * 50)
    
    # Create model
    model = create_model(
        image_size=32,
        image_channels=3,
        base_channels=128
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model created with {num_params:,} parameters")
    
    # Test forward pass
    x = torch.randn(4, 3, 32, 32)
    t = torch.randint(0, 1000, (4,))
    
    with torch.no_grad():
        output = model(x, t)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print("✓ Model forward pass works!\n")


# Example 3: Training one step
def example_training():
    """Demonstrate one training step."""
    print("=" * 50)
    print("Example 3: Training Step")
    print("=" * 50)
    
    # Setup
    device = "cpu"
    model = create_model(image_size=32, image_channels=3, base_channels=64)
    diffusion = DiffusionProcess(timesteps=1000, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    
    # Fake batch of images
    images = torch.randn(8, 3, 32, 32)
    t = torch.randint(0, 1000, (8,))
    
    # Training step
    loss = diffusion.training_losses(model, images, t)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"Loss: {loss.item():.4f}")
    print("✓ Training step works!\n")


# Example 4: Using configurations
def example_config():
    """Demonstrate configuration usage."""
    print("=" * 50)
    print("Example 4: Configurations")
    print("=" * 50)
    
    # Get CIFAR-10 config
    config = get_config("cifar10")
    
    print("CIFAR-10 Configuration:")
    print(f"  Image size: {config.image_size}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Timesteps: {config.timesteps}")
    print(f"  Learning rate: {config.learning_rate}")
    print(f"  Beta schedule: {config.beta_schedule}")
    print("✓ Configuration loaded!\n")


# Example 5: Minimal training loop
def example_minimal_training():
    """Demonstrate a minimal training loop."""
    print("=" * 50)
    print("Example 5: Minimal Training Loop")
    print("=" * 50)
    
    # Setup
    device = "cpu"
    model = create_model(image_size=32, image_channels=3, base_channels=64)
    diffusion = DiffusionProcess(timesteps=100, device=device)  # Fewer steps for demo
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    
    # Minimal training loop
    model.train()
    for epoch in range(3):  # Just 3 epochs for demo
        # Fake batch
        images = torch.randn(4, 3, 32, 32)
        t = torch.randint(0, 100, (4,))
        
        # Forward and backward
        loss = diffusion.training_losses(model, images, t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch}: Loss = {loss.item():.4f}")
    
    print("✓ Minimal training complete!\n")


# Example 6: Sampling
def example_sampling():
    """Demonstrate sampling."""
    print("=" * 50)
    print("Example 6: Sampling (this will take a moment...)")
    print("=" * 50)
    
    # Setup
    device = "cpu"
    model = create_model(image_size=32, image_channels=3, base_channels=64)
    diffusion = DiffusionProcess(timesteps=50, device=device)  # Fewer steps for demo
    
    # Sample
    model.eval()
    with torch.no_grad():
        samples = diffusion.p_sample_loop(
            model,
            shape=(1, 3, 32, 32)
        )
    
    print(f"Generated sample shape: {samples.shape}")
    print("✓ Sampling works!\n")


if __name__ == "__main__":
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 10 + "DDPM Implementation - Quick Examples" + " " * 11 + "║")
    print("╚" + "═" * 58 + "╝")
    print("\n")
    
    # Run all examples
    example_diffusion_process()
    example_model()
    example_training()
    example_config()
    example_minimal_training()
    example_sampling()
    
    print("=" * 50)
    print("All examples completed successfully!")
    print("=" * 50)
    print("\nNext steps:")
    print("  1. Install dependencies: pip install -r requirements.txt")
    print("  2. Train a model: python train.py --dataset cifar10")
    print("  3. Generate samples: python sample.py --checkpoint <path>")
    print("\nFor more details, see README.md")
    print()
