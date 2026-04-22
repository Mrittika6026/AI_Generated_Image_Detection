# AI-Generated Image Detection

Binary classification of real vs. AI-generated images using contrastive learning with frequency-domain analysis.

## Overview

This project explores three contrastive learning strategies for detecting Stable Diffusion and gemini model generated images, all built on a dual-branch architecture that fuses spatial (EfficientNet-B4) and frequency (DCT) features.

| Notebook | Loss Objective | Internal Acc | External Acc (CIFAKE) | Internal ROC-AUC | External ROC-AUC |
|---|---|---|---|---|---|
| `con-learning-supcon-freq` | SupCon | 96.94% | 73.62% | 0.9959 | 0.8215 |
| `lasted-freq-domain-paired-captions` | LASTED (image + caption) | 96.83% | 73.70% | 0.9951 | 0.8170 |
| `lasted-supcon-combined-freq` | LASTED + SupCon | 97.13% | 73.31% | 0.9963 | 0.8089 |

## Architecture

```
Input Image (300×300)
       │
       ├──► EfficientNet-B4 ──► 1792-d spatial features
       │
       └──► DCT Patch Branch ──► 128-d frequency features
                                        │
                               concat (1920-d fused)
                                        │
                            ┌───────────┴───────────┐
                     Projection Head            Classifier
                    (contrastive phase)       (fine-tuning phase)
```

**DCT branch**: grayscale input is split into 8×8 patches, 2D DCT is applied per patch, and coefficients are projected to 128-d via an MLP.

**Training**: two-phase pipeline — contrastive pre-training (up to 100 epochs, gradient accumulation, cosine annealing LR), followed by supervised fine-tuning with a frozen encoder for the first 10 epochs and early stopping on validation loss.

## Dataset

- **Training/Validation/Test**: COCO images paired with Stable Diffusion generated counterparts (~8,600 train / ~1,500 val / ~4,300 test). Split is stratified at the `image_id` level to prevent leakage.
- **External generalization**: [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) (20,000 images, unseen during training).

## Requirements

```bash
pip install torch torchvision scipy scikit-learn wandb transformers tqdm pillow pandas
```

Experiments were run on a Tesla T4 (16 GB) via Kaggle.

## Usage

Each notebook is self-contained and follows the same structure:

1. Set dataset paths (`RAW_TRAIN_ROOT`, `RAW_TEST_ROOT`) and W&B credentials.
2. Run all cells — the dataset builder copies images into `train/val/test` splits on first run.
3. Phase 1 saves `supcon_encoder_freq.pth` (best contrastive checkpoint).
4. Phase 2 saves `classification_model_*.pth` and `deployment_config.json`.

