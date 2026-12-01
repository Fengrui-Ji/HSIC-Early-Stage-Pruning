# Experimental Training Logs

This directory contains the experimental training logs for our paper:

**An Early-Stage Structural Pruning Framework based on Kernelized Dependence for Convolutional Neural Networks**

The provided logs record the experimental results of our proposed early-stage structural pruning framework across different network architectures and datasets.

## Experimental Configurations

| Model | Dataset | FLOPs Reduction | LR Schedule | Training Epochs |
| :--- | :--- | :---: | :---: | :---: |
| GoogLeNet | CIFAR-100 | 60% | Cosine Annealing | 350 |
| ResNet-56 | CIFAR-10 | 56% | Cosine Annealing | 350 |
| ResNet-110 | CIFAR-10 | 67% | Step Decay | 300 |
| VGG-16 | CIFAR-100 | 50% | Step Decay | 300 |

## Reproducibility

We provide these experimental logs to improve the transparency and
reproducibility of our work.

The complete source code, detailed experimental configurations, and
implementation details will be made publicly available in subsequent releases.