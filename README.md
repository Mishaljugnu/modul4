# Generative AI Experiments

A collection of hands-on experiments covering parameter-efficient language-model
fine-tuning, text-to-image generation, Gaussian Splatting workflows, and the
core mechanics of diffusion models.

## Experiments

| Experiment | What it demonstrates | Compute |
|---|---|---|
| `lora-finetuning` | QLoRA/LoRA supervised fine-tuning with Qwen 2.5 1.5B | CUDA GPU |
| `stable-diffusion` | Text-to-image generation and guidance-scale comparison | CUDA GPU recommended |
| `gaussian-splatting` | Image capture → COLMAP poses → Gaussian Splatting reconstruction | CUDA GPU |
| `toy-diffusion` | A small DDPM trained on 2D two-moons data | CPU-friendly, but training is long |

## Repository structure

```text
generative-ai-experiments/
├── lora-finetuning/
│   ├── train.py
│   └── README.md
├── stable-diffusion/
│   ├── generate.py
│   └── README.md
├── gaussian-splatting/
│   ├── quickstart.sh
│   ├── requirements.txt
│   └── README.md
├── toy-diffusion/
│   ├── train.py
│   ├── diffusion_2d_toy.png
│   ├── requirements.txt
│   └── README.md
├── docs/
│   └── architecture.md
├── .gitignore
└── LICENSE
```

## Important scope notes

These are learning/research experiments, not production AI services.

- The LoRA experiment uses a pretrained Qwen model and a small subset of
  OpenHermes as a pipeline demonstration. It should not be presented as a
  domain-specific fine-tune.
- Stable Diffusion uses a pretrained model; the experiment investigates
  generation parameters rather than training a diffusion model from scratch.
- The Gaussian Splatting experiment uses Nerfstudio tooling rather than a
  custom Gaussian Splatting implementation.
- The toy DDPM implements the forward noising process, noise prediction,
  reverse sampling, and visualization on synthetic two-moons data.

No model weights, downloaded datasets, generated personal voice data, or large
runtime artifacts are committed to this repository.

## License

See `LICENSE`.
