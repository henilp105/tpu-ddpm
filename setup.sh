#!/bin/bash
# Setup script for DDPM implementation

echo "╔══════════════════════════════════════════════════════════╗"
echo "║          DDPM Implementation - Setup Script              ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "  Python version: $python_version"

# Check if pip is available
if ! command -v pip &> /dev/null; then
    echo "  ✗ pip not found. Please install pip."
    exit 1
fi
echo "  ✓ pip is available"
echo ""

# Create virtual environment (optional but recommended)
read -p "Create a virtual environment? (y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Creating virtual environment..."
    python -m venv venv
    echo "  ✓ Virtual environment created"
    echo ""
    echo "  To activate it, run:"
    echo "    source venv/bin/activate  (Linux/Mac)"
    echo "    venv\\Scripts\\activate     (Windows)"
    echo ""
    read -p "Activate now and continue? (y/n) " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        source venv/bin/activate
    fi
fi

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt
echo "  ✓ Dependencies installed"
echo ""

# Create necessary directories
echo "Creating project directories..."
mkdir -p data
mkdir -p checkpoints
mkdir -p samples
mkdir -p outputs
echo "  ✓ Directories created:"
echo "    - data/         (datasets will be downloaded here)"
echo "    - checkpoints/  (model checkpoints)"
echo "    - samples/      (training samples)"
echo "    - outputs/      (generated samples)"
echo ""

# Check for CUDA
echo "Checking for CUDA..."
python -c "import torch; print('  ✓ PyTorch installed'); print(f'  CUDA available: {torch.cuda.is_available()}'); print(f'  CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null
echo ""

# Make scripts executable
echo "Making scripts executable..."
chmod +x train_cifar10.sh
chmod +x generate_samples.sh
echo "  ✓ Scripts are now executable"
echo ""

echo "╔══════════════════════════════════════════════════════════╗"
echo "║                  Setup Complete! ✓                       ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Quick start guide:"
echo ""
echo "1. Test the implementation:"
echo "   python examples.py"
echo ""
echo "2. Train on CIFAR-10:"
echo "   ./train_cifar10.sh"
echo "   or"
echo "   python train.py --dataset cifar10 --use_ema"
echo ""
echo "3. Generate samples:"
echo "   ./generate_samples.sh ./checkpoints/final_model.pt"
echo "   or"
echo "   python sample.py --checkpoint <path> --num_samples 64"
echo ""
echo "For more information, see README.md"
echo ""
