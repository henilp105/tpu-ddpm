"""
Test script to verify the DDPM implementation.
Run this to check if everything is working correctly.
"""

import sys
import torch

def test_imports():
    """Test if all required packages can be imported."""
    print("Testing imports...")
    try:
        import torch
        import torchvision
        import numpy
        import matplotlib
        from tqdm import tqdm
        print("  ✓ All required packages imported successfully")
        return True
    except ImportError as e:
        print(f"  ✗ Import error: {e}")
        return False


def test_modules():
    """Test if all custom modules can be imported."""
    print("\nTesting custom modules...")
    try:
        from ddpm import DiffusionProcess
        from model import UNet, create_model
        from utils import EMA, get_optimizer, save_checkpoint, load_checkpoint
        from config import get_config, DiffusionConfig
        print("  ✓ All custom modules imported successfully")
        return True
    except ImportError as e:
        print(f"  ✗ Import error: {e}")
        return False


def test_diffusion_process():
    """Test the diffusion process."""
    print("\nTesting diffusion process...")
    try:
        from ddpm import DiffusionProcess
        
        diffusion = DiffusionProcess(timesteps=10, device="cpu")
        x = torch.randn(2, 3, 32, 32)
        t = torch.tensor([5, 7])
        x_noisy = diffusion.q_sample(x, t)
        
        assert x_noisy.shape == x.shape, "Shape mismatch in q_sample"
        print("  ✓ Diffusion process works")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_model():
    """Test the UNet model."""
    print("\nTesting UNet model...")
    try:
        from model import create_model
        
        model = create_model(image_size=32, image_channels=3, base_channels=64)
        x = torch.randn(2, 3, 32, 32)
        t = torch.randint(0, 100, (2,))
        
        with torch.no_grad():
            output = model(x, t)
        
        assert output.shape == x.shape, "Shape mismatch in model output"
        print("  ✓ UNet model works")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_training_step():
    """Test a single training step."""
    print("\nTesting training step...")
    try:
        from ddpm import DiffusionProcess
        from model import create_model
        
        model = create_model(image_size=32, image_channels=3, base_channels=64)
        diffusion = DiffusionProcess(timesteps=100, device="cpu")
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
        
        # Fake batch
        images = torch.randn(4, 3, 32, 32)
        t = torch.randint(0, 100, (4,))
        
        # Training step
        loss = diffusion.training_losses(model, images, t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0, "Loss should be positive"
        print(f"  ✓ Training step works (loss: {loss.item():.4f})")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_sampling():
    """Test sampling."""
    print("\nTesting sampling (this may take a moment)...")
    try:
        from ddpm import DiffusionProcess
        from model import create_model
        
        model = create_model(image_size=32, image_channels=3, base_channels=64)
        diffusion = DiffusionProcess(timesteps=10, device="cpu")  # Fewer steps for testing
        
        model.eval()
        with torch.no_grad():
            samples = diffusion.p_sample_loop(model, shape=(1, 3, 32, 32))
        
        assert samples.shape == (1, 3, 32, 32), "Shape mismatch in samples"
        print("  ✓ Sampling works")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_utils():
    """Test utility functions."""
    print("\nTesting utility functions...")
    try:
        from utils import EMA, count_parameters
        from model import create_model
        
        model = create_model(image_size=32, image_channels=3, base_channels=64)
        
        # Test EMA
        ema = EMA(model, decay=0.999)
        ema.update(model)
        
        # Test parameter counting
        num_params = count_parameters(model)
        assert num_params > 0, "Model should have parameters"
        
        print(f"  ✓ Utility functions work (model has {num_params:,} parameters)")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_config():
    """Test configuration."""
    print("\nTesting configuration...")
    try:
        from config import get_config, DiffusionConfig
        
        config = get_config("cifar10")
        assert config.image_size == 32, "CIFAR-10 image size should be 32"
        assert config.timesteps == 1000, "Default timesteps should be 1000"
        
        # Custom config
        custom_config = DiffusionConfig(image_size=64, timesteps=500)
        assert custom_config.image_size == 64, "Custom config not working"
        
        print("  ✓ Configuration works")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_cuda():
    """Test CUDA availability."""
    print("\nChecking CUDA...")
    if torch.cuda.is_available():
        print(f"  ✓ CUDA is available (version {torch.version.cuda})")
        print(f"    Device: {torch.cuda.get_device_name(0)}")
        return True
    else:
        print("  ⚠ CUDA is not available (will use CPU)")
        return True  # Not a failure


def main():
    """Run all tests."""
    print("=" * 60)
    print("DDPM Implementation - Test Suite")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_modules,
        test_diffusion_process,
        test_model,
        test_training_step,
        test_sampling,
        test_utils,
        test_config,
        test_cuda
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"  ✗ Unexpected error: {e}")
            results.append(False)
    
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ All tests passed! The implementation is ready to use.")
        print("\nNext steps:")
        print("  1. Train a model: python train.py --dataset cifar10 --use_ema")
        print("  2. Generate samples: python sample.py --checkpoint <path>")
        return 0
    else:
        print("\n✗ Some tests failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
