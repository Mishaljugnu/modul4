# Architecture

## 1. LoRA / QLoRA

```text
Pretrained Qwen 2.5 1.5B
        ↓
4-bit quantized base model
        ↓
LoRA adapters on attention projections
        ↓
SFT dataset formatting
        ↓
Supervised fine-tuning
        ↓
LoRA adapter checkpoint
        ↓
Inference
```

The base language model is pretrained. The experiment trains adapter parameters
rather than the entire model.

## 2. Stable Diffusion

```text
Text prompt
    ↓
Tokenizer / text encoder
    ↓
Diffusion pipeline
    ↓
Denoising conditioned by text
    ↓
VAE decoding
    ↓
Generated image
```

The guidance-scale experiment holds the prompt and seed constant while changing
guidance strength.

## 3. Gaussian Splatting

```text
Object photographs
        ↓
COLMAP camera / pose estimation
        ↓
Nerfstudio dataset
        ↓
Splatfacto training
        ↓
Interactive 3D viewer / render
```

This repository documents the workflow; it does not contain a trained 3D scene.

## 4. Toy DDPM

```text
Two-moons data
      ↓
Forward diffusion q(x_t | x_0)
      ↓
Noisy 2D point
      ↓
MLP predicts added noise
      ↓
Reverse diffusion
      ↓
Generated two-moons-like samples
```
