#!/bin/bash
# Quick training script for CIFAR-10 with recommended settings

echo "Starting DDPM training on CIFAR-10..."
echo "This will train for 100 epochs with EMA enabled."
echo ""

python train.py \
    --dataset cifar10 \
    --data_dir ./data \
    --epochs 100 \
    --batch_size 128 \
    --lr 2e-4 \
    --timesteps 1000 \
    --beta_schedule linear \
    --use_ema \
    --ema_decay 0.9999 \
    --base_channels 128 \
    --checkpoint_dir ./checkpoints \
    --sample_dir ./samples \
    --save_interval 10 \
    --sample_interval 5 \
    --num_workers 4

echo ""
echo "Training complete!"
echo "Checkpoints saved in ./checkpoints/"
echo "Training samples saved in ./samples/"
