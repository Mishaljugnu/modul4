# Tiny DDPM on 2D Two-Moons Data

A small diffusion-model implementation designed to make the mechanics of a
DDPM visible without training an image model.

## What it demonstrates

- Linear beta noise schedule
- Forward diffusion
- Random timestep sampling
- Noise prediction with a small MLP
- Reverse diffusion sampling
- Visualization of original, noisy, and generated data

The model is trained on synthetic two-moons data.

## Run

```bash
pip install -r requirements.txt
python train.py
```

The default experiment uses 5,000 optimization steps on CPU. This is intended
as a learning experiment rather than a fast production demo.

## Included result

`diffusion_2d_toy.png` is the visualization produced by the original lab run.

## Why this is useful

Unlike the Stable Diffusion experiment, this one exposes the core diffusion
math and sampling loop directly instead of hiding it behind a pretrained
pipeline.
