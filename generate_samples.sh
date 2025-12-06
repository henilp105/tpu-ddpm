#!/bin/bash
# Quick sampling script

if [ -z "$1" ]; then
    echo "Usage: ./generate_samples.sh <checkpoint_path>"
    echo "Example: ./generate_samples.sh ./checkpoints/final_model.pt"
    exit 1
fi

CHECKPOINT=$1

echo "Generating samples from checkpoint: $CHECKPOINT"
echo ""

python sample.py \
    --checkpoint $CHECKPOINT \
    --num_samples 64 \
    --batch_size 64 \
    --timesteps 1000 \
    --beta_schedule linear \
    --use_ema \
    --output_dir ./outputs \
    --visualize_process \
    --interpolation \
    --interpolation_steps 10

echo ""
echo "Sample generation complete!"
echo "Outputs saved in ./outputs/"
