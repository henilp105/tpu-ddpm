import argparse
import os
from pathlib import Path

import torch
import torchvision.utils as vutils
import torch_xla.core.xla_model as xm

from diffusion import prepare_noise_schedule, p_sample_loop
from model import UNet


def parse_args():
    parser = argparse.ArgumentParser(description="DDPM sampling on TPU")
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--num_samples", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--out", type=str, default="./samples")
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--beta_start", type=float, default=1e-4)
    parser.add_argument("--beta_end", type=float, default=2e-2)
    return parser.parse_args()


def main():
    args = parse_args()
    device = xm.xla_device()

    model = UNet()
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    schedule = prepare_noise_schedule(args.timesteps)
    schedule = {k: v.to(device) for k, v in schedule.items()}

    os.makedirs(args.out, exist_ok=True)

    remaining = args.num_samples
    sample_id = 0
    while remaining > 0:
        bsz = min(args.batch_size, remaining)
        imgs = p_sample_loop(model, (bsz, 3, 32, 32), schedule, device)
        imgs = torch.clamp((imgs + 1) * 0.5, 0, 1)
        for i in range(bsz):
            vutils.save_image(imgs[i], os.path.join(args.out, f"sample_{sample_id + i:05d}.png"))
        remaining -= bsz
        sample_id += bsz
        xm.mark_step()

    if xm.is_master_ordinal():
        print(f"Saved {args.num_samples} samples to {args.out}")


if __name__ == "__main__":
    main()
