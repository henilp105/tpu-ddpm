# Denoising Diffusion Probabilistic Models (DDPM)

A complete PyTorch implementation of **Denoising Diffusion Probabilistic Models** from the paper ["Denoising Diffusion Probabilistic Models"](https://arxiv.org/abs/2006.11239) by Ho et al. (2020).

## Overview

This repository contains a full implementation of DDPM, including:
- ✅ Forward and reverse diffusion processes
- ✅ UNet architecture with time embeddings and attention
- ✅ Training algorithm (Algorithm 1 from the paper)
- ✅ Sampling algorithm (Algorithm 2 from the paper)
- ✅ Multiple noise schedules (linear, cosine, quadratic)
- ✅ Exponential Moving Average (EMA) for stable generation
- ✅ Support for multiple datasets (CIFAR-10, MNIST, etc.)

## Installation

1. Clone this repository:
```bash
cd ddpm
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Requirements
- Python 3.8+
- PyTorch 2.0+
- torchvision
- numpy
- matplotlib
- tqdm
- einops

## Project Structure

```
ddpm/
├── ddpm.pdf                 # Original paper
├── ddpm.py                  # Diffusion process implementation
├── model.py                 # UNet model architecture
├── train.py                 # Training script
├── sample.py                # Sampling/generation script
├── utils.py                 # Utility functions
├── config.py                # Configuration presets
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Usage

### Training

Train a DDPM model on CIFAR-10:

```bash
python train.py --dataset cifar10 --epochs 100 --batch_size 128
```

Train with EMA (recommended for better sample quality):

```bash
python train.py --dataset cifar10 --use_ema --ema_decay 0.9999
```

Additional training options:
```bash
python train.py \
  --dataset cifar10 \
  --epochs 100 \
  --batch_size 128 \
  --lr 2e-4 \
  --timesteps 1000 \
  --beta_schedule linear \
  --use_ema \
  --checkpoint_dir ./checkpoints \
  --sample_dir ./samples \
  --save_interval 10 \
  --sample_interval 5
```

### Sampling

Generate samples from a trained model:

```bash
python sample.py --checkpoint ./checkpoints/final_model.pt --num_samples 64
```

Generate samples and visualize the diffusion process:

```bash
python sample.py \
  --checkpoint ./checkpoints/final_model.pt \
  --num_samples 64 \
  --visualize_process \
  --interpolation \
  --use_ema
```

## Configuration

The `config.py` file contains preset configurations for common datasets:

- **CIFAR10_CONFIG**: 32x32 RGB images
- **MNIST_CONFIG**: 28x28 grayscale images
- **CELEBA_64_CONFIG**: 64x64 face images
- **IMAGENET_64_CONFIG**: 64x64 ImageNet images

You can also create custom configurations by modifying the `DiffusionConfig` dataclass.

## Key Implementation Details

### Diffusion Process

The forward diffusion process gradually adds Gaussian noise to data:

$$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}x_{t-1}, \beta_t I)$$

The reverse process learns to denoise:

$$p_\theta(x_{t-1} | x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \Sigma_\theta(x_t, t))$$

### Training Objective

The simplified training objective (L_simple from Equation 14):

$$L_{\text{simple}} = \mathbb{E}_{t, x_0, \epsilon} \left[ \| \epsilon - \epsilon_\theta(x_t, t) \|^2 \right]$$

This is implemented in `ddpm.py` in the `training_losses` method.

### Model Architecture

The UNet model includes:
- Residual blocks with time embeddings
- Self-attention at multiple resolutions
- Downsampling and upsampling paths with skip connections
- Sinusoidal position embeddings for timesteps

### Noise Schedules

Three noise schedules are supported:
1. **Linear**: Linear interpolation from β_start to β_end
2. **Cosine**: Cosine schedule (smoother, often better quality)
3. **Quadratic**: Quadratic interpolation

## Results

After training, you'll find:
- **Checkpoints**: Saved in `./checkpoints/`
- **Training samples**: Generated during training in `./samples/`
- **Final outputs**: Generated samples in `./outputs/`

## Paper Reference

If you use this code, please cite the original paper:

```bibtex
@inproceedings{ho2020denoising,
  title={Denoising Diffusion Probabilistic Models},
  author={Ho, Jonathan and Jain, Ajay and Abbeel, Pieter},
  booktitle={Advances in Neural Information Processing Systems},
  year={2020}
}
```

## Implementation Notes

### Key Algorithms

**Algorithm 1 (Training)**:
```python
1. Sample x_0 from data
2. Sample t uniformly from {1, ..., T}
3. Sample noise ε ~ N(0, I)
4. Compute loss: ||ε - ε_θ(√ᾱ_t x_0 + √(1-ᾱ_t) ε, t)||²
5. Update θ using gradient descent
```

**Algorithm 2 (Sampling)**:
```python
1. Sample x_T ~ N(0, I)
2. For t = T, ..., 1:
   - Predict ε_θ(x_t, t)
   - Compute x_{t-1} from x_t and predicted noise
   - Add noise z ~ N(0, I) if t > 1
3. Return x_0
```

### Differences from Paper

This implementation stays very close to the original paper. Key features:
- Uses the simplified objective L_simple (Equation 14)
- Implements fixed variance (not learned)
- UNet architecture matches the paper's description
- EMA for improved sample quality

## Tips for Training

1. **Use EMA**: The `--use_ema` flag significantly improves sample quality
2. **Cosine schedule**: Often works better than linear for natural images
3. **Batch size**: Larger batches (128-256) generally work better
4. **Learning rate**: 2e-4 is a good default (from the paper)
5. **Timesteps**: 1000 is standard, but 500 can work for faster training
6. **Patience**: DDPM requires significant training time (50-100+ epochs)

## Troubleshooting

**Out of memory**:
- Reduce `--batch_size`
- Reduce `--base_channels`
- Use gradient checkpointing (not implemented yet)

**Poor sample quality**:
- Train longer (100+ epochs)
- Use EMA (`--use_ema`)
- Try cosine schedule (`--beta_schedule cosine`)
- Verify images are normalized to [-1, 1]

**Slow sampling**:
- Each sample requires T (e.g., 1000) forward passes
- Use fewer timesteps for faster sampling (at quality cost)
- Consider DDIM sampling for faster generation (not implemented)

## Extensions

Possible extensions to this implementation:
- [ ] DDIM sampling for faster generation
- [ ] Conditional generation (class-conditional)
- [ ] Improved UNet with more attention mechanisms
- [ ] FID/IS evaluation metrics
- [ ] Multi-GPU training
- [ ] Gradient checkpointing for memory efficiency
- [ ] Learned variance (Improved DDPM)
- [ ] Latent diffusion models

## License

This implementation is provided for educational purposes. Please refer to the original paper for full details.

## Acknowledgments

- Original paper: [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- Authors: Jonathan Ho, Ajay Jain, Pieter Abbeel
