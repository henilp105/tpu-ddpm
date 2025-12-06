# TPU DDPM (PyTorch/XLA)

Minimal DDPM reproduction of the Ho et al. paper for CIFAR-10 32x32 on a TPU v5e-8 using PyTorch/XLA. The model predicts noise (epsilon) with a U-Net backbone, linear beta schedule (1e-4→2e-2, T=1000), simplified MSE objective, and fixed variance sampling.

## Environment
- TPU v5e-8 (single host)
- PyTorch/XLA 2.3 (or matching torch/torchvision versions)

Install the wheels published for your TPU runtime (example for Debian/Ubuntu):
```bash
pip install torch==2.3.0 torchvision==0.18.0 \
  https://storage.googleapis.com/tpu-pytorch/wheels/tpuvm/torch_xla-2.3-cp310-cp310-linux_x86_64.whl
```

## Training
```bash
python -m torch_xla.distributed.xla_multiprocessing \
  --num_processes=8 --start_method=fork src/train.py \
  --data_dir=./data --output_dir=./outputs \
  --batch_size=64 --epochs=800 --lr=2e-4
```
- Per-core batch size; global = batch_size * 8.
- CIFAR-10 is downloaded to `data_dir` on first run.
- Checkpoints are saved to `output_dir` every `ckpt_every` steps (master core only).

## Sampling
```bash
python src/sample.py --ckpt ./outputs/model_step_5000.pt --num_samples 64 --out ./samples
```
Images are written as PNGs; inputs/outputs are scaled to [-1,1] during training.

## Files
- `src/model.py` — U-Net with group norm, sinusoidal time embedding, attention at 16x16.
- `src/diffusion.py` — beta schedule, forward noise, and reverse sampling.
- `src/data.py` — CIFAR-10 loader with distributed sampler.
- `src/train.py` — PyTorch/XLA training loop (epsilon-prediction objective).
- `src/sample.py` — Sampling loop from a checkpoint.
- `src/config.py` — Default hyperparameters for CIFAR-10.
