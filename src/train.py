import argparse
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.optim as optim
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl
import torch_xla.distributed.xla_multiprocessing as xmp

from config import TrainConfig
from data import get_cifar10_dataloader
from diffusion import prepare_noise_schedule, q_sample
from model import UNet


def parse_args():
    parser = argparse.ArgumentParser(description="DDPM training on TPU with PyTorch/XLA")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--batch_size", type=int, default=64, help="Per-core batch size")
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--ckpt_every", type=int, default=5000)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=2e-2)
    return parser.parse_args()


def train_loop(rank: int, flags):
    torch.manual_seed(flags.seed + rank)
    device = xm.xla_device()

    config = TrainConfig(
        data_dir=flags.data_dir,
        batch_size_per_core=flags.batch_size,
        num_epochs=flags.epochs,
        lr=flags.lr,
        timesteps=flags.timesteps,
        beta_start=flags.beta_start,
        beta_end=flags.beta_end,
        log_every=flags.log_every,
        ckpt_every=flags.ckpt_every,
        output_dir=flags.output_dir,
        num_workers=flags.num_workers,
        seed=flags.seed,
    )

    # Data
    train_loader = get_cifar10_dataloader(
        data_dir=config.data_dir,
        batch_size_per_core=config.batch_size_per_core,
        world_size=xm.xrt_world_size(),
        rank=xm.get_ordinal(),
        num_workers=config.num_workers,
    )
    device_loader = pl.MpDeviceLoader(train_loader, device)

    # Model
    model = UNet()
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    schedule = prepare_noise_schedule(config.timesteps)
    schedule = {k: v.to(device) for k, v in schedule.items()}

    global_step = 0
    os.makedirs(config.output_dir, exist_ok=True)

    for epoch in range(config.num_epochs):
        train_loader.sampler.set_epoch(epoch)
        for batch in device_loader:
            model.train()
            imgs, _ = batch
            imgs = imgs.to(device)
            bsz = imgs.shape[0]
            t = torch.randint(0, config.timesteps, (bsz,), device=device, dtype=torch.long)
            noise = torch.randn_like(imgs)
            x_noisy = q_sample(
                imgs,
                t,
                noise,
                schedule["sqrt_alphas_cumprod"],
                schedule["sqrt_one_minus_alphas_cumprod"],
            )
            pred_noise = model(x_noisy, t)
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            if config.grad_clip is not None:
                xm.clip_grad_norm_(model.parameters(), config.grad_clip)
            xm.optimizer_step(optimizer)
            xm.mark_step()

            if global_step % config.log_every == 0:
                loss_val = xm.mesh_reduce("loss", loss.item(), lambda x: sum(x) / len(x))
                if xm.is_master_ordinal():
                    print(f"Epoch {epoch} Step {global_step} Loss {loss_val:.4f}")

            if global_step > 0 and global_step % config.ckpt_every == 0 and xm.is_master_ordinal():
                ckpt_path = os.path.join(config.output_dir, f"model_step_{global_step}.pt")
                xm.save(model.state_dict(), ckpt_path)

            global_step += 1


def _mp_fn(rank, flags):
    train_loop(rank, flags)


if __name__ == "__main__":
    flags = parse_args()
    xmp.spawn(_mp_fn, args=(flags,), nprocs=8, start_method="fork")
