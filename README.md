# CIFAR-10 CNN Example

This repository contains a minimal PyTorch training script that downloads CIFAR-10, builds a simple CNN, and trains/evaluates it.

## Requirements

- Python 3.9+
- `torch` and `torchvision`

## Usage

```bash
python train_cifar10_cnn.py --epochs 10 --batch-size 128
```

The script will download CIFAR-10 into a local `data/` directory and print training loss plus test accuracy each epoch.
