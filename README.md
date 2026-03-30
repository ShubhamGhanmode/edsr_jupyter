# Architectural Analysis of EDSR Models for Image Super-Resolution

AI/ML and computer vision project built with **PyTorch** that trains and evaluates a deep learning model for **image super-resolution**, turning low-quality images into sharper high-resolution outputs. This project demonstrates hands-on experience in **machine learning**, **deep learning**, **neural networks**, **model training**, **evaluation**, and **applied research** through an end-to-end image enhancement pipeline.

This repository contains a complete Jupyter notebook that covers:

- dataset download and preprocessing
- LR-HR patch generation with augmentation
- EDSR model implementation from scratch
- training and validation with PSNR tracking
- quantitative evaluation using PSNR, SSIM, and LPIPS
- qualitative analysis through residual maps, edge maps, error maps, and feature-map visualization
- architectural comparison across multiple EDSR variants

## Project Overview

The goal of this project is to reconstruct a high-resolution image from a low-resolution input and study how architectural changes in EDSR affect reconstruction quality.

The notebook implements an end-to-end experimental pipeline:

1. Download the **DIV2K** dataset.
2. Generate paired **low-resolution (LR)** and **high-resolution (HR)** patches using bicubic downsampling.
3. Train an EDSR model with configurable residual blocks and channel width.
4. Evaluate the trained model against a bicubic baseline.
5. Compare multiple EDSR configurations to analyze the trade-off between model size and image quality.

## Key Highlights

- Built a configurable **EDSR architecture** with residual blocks and PixelShuffle upsampling.
- Trained on **DIV2K** with patch-based sampling and on-the-fly augmentation.
- Used **L1 loss**, **Adam**, and a **MultiStepLR** scheduler for optimization.
- Measured reconstruction quality with **PSNR**, **SSIM**, and **LPIPS**.
- Visualized model behaviour using:
  - full-image and patch-level SR comparisons
  - residual difference maps
  - edge reconstruction analysis
  - pixel error maps and error histograms
  - intermediate feature maps captured with forward hooks

## Best Results

The strongest saved notebook configuration was **EDSR-Best** with:

- **32 residual blocks**
- **192 feature channels**
- **patch size 160**
- **235 training epochs completed** before a CUDA runtime interruption

| Model | Blocks | Channels | Epochs | Patch Size | PSNR | SSIM | LPIPS | Parameters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EDSR-Small | 16 | 64 | 60 | 96 | 25.90 | 0.694 | 0.412 | 1.81M |
| EDSR-Medium | 32 | 128 | 100 | 96 | 26.12 | 0.702 | 0.373 | 11.96M |
| EDSR-Mid-Long | 32 | 128 | 300 | 128 | 26.80 | 0.726 | 0.291 | 11.96M |
| EDSR-40-Blocks | 40 | 128 | 300 | 128 | 26.86 | 0.728 | 0.288 | 14.32M |
| EDSR-Best | 32 | 192 | 235 | 160 | 27.00 | 0.733 | 0.278 | 26.90M |

## Technical Workflow

### 1. Dataset Preparation

- The notebook downloads the **DIV2K** dataset using `kagglehub`.
- HR images are cropped into patches.
- LR patches are created from HR patches using **bicubic downsampling**.
- Training-time augmentation includes flips and rotations.

### 2. Model Architecture

The implemented EDSR pipeline contains:

- initial convolution head
- stack of residual blocks
- convolution after the residual body
- PixelShuffle upsampling layer
- final RGB reconstruction layer

### 3. Training Setup

- Loss: `L1Loss`
- Optimizer: `Adam`
- Scheduler: `MultiStepLR`
- Scale factor: `x4`
- Main training configuration in the notebook:
  - batch size: `8`
  - epochs: `300`
  - channels: `192`
  - residual blocks: `32`
  - patch size: `160`

### 4. Evaluation

The notebook evaluates super-resolution quality using:

- **PSNR** for reconstruction fidelity
- **SSIM** for structural similarity
- **LPIPS** for perceptual similarity

It also compares EDSR outputs with **bicubic interpolation** as the baseline.

## How To Run

### Requirements

- Python 3.10+
- Jupyter Notebook / JupyterLab
- A CUDA-capable GPU is strongly recommended for training

Install the main dependencies:

```bash
pip install torch torchvision matplotlib numpy opencv-python scikit-image lpips kagglehub jupyter
```

### Run the notebook

```bash
jupyter notebook "EDSR notebook.ipynb"
```

Then execute the cells in order.

## Important Notes

- The notebook can train a model from scratch and save `best_edsr_model.pth`.
- The **architecture comparison / experimentation section** expects multiple pretrained checkpoint files such as:
  - `model_light_16_64_60.pth`
  - `model_mid_32_128_100.pth`
  - `model_mid_long_32_128_300.pth`
  - `model_heavy_res_40_128_300.pth`
  - `model_heavy_channel_32_192_300.pth`
- These checkpoint files are **not included** in the current repository.
- The report notes that the longest training run stopped at epoch 235 because of a CUDA runtime issue after more than 20 hours of training, but the model had already reached near-saturated performance.

## Outputs Generated By The Notebook

Depending on which sections you execute, the notebook generates:

- `best_edsr_model.pth`
- `training_log.csv`
- `sr_comparison_full.png`
- `sr_comparison_patch.png`
- `final_paper_visualization.png`
- `final_edge_visualization.png`
- `final_error_visualization.png`

## Limitations

- This repository is notebook-centric rather than packaged as a reusable Python module.
- Full reproduction of the experimentation section requires external checkpoint files that are not committed here.
- Training large EDSR variants is computationally expensive and best suited to GPU hardware.

## References

- Bee Lim, Sanghyun Son, Heewon Kim, Seungjun Nah, and Kyoung Mu Lee, **Enhanced Deep Residual Networks for Single Image Super-Resolution**, 2017.  
  Paper: <https://arxiv.org/abs/1707.02921>
- DIV2K dataset

## Author Note

This project was completed as a college assignment and is being published here as a portfolio piece to showcase practical work in:

- deep learning
- computer vision
- PyTorch model development
- experiment design and evaluation
- technical reporting and result analysis
