# QLoRA Fine-Tuning Experiment

This experiment demonstrates parameter-efficient supervised fine-tuning of
`Qwen2.5-1.5B-Instruct` using Unsloth, 4-bit quantization, and LoRA adapters.

## What is actually trained?

The base Qwen model remains pretrained. The experiment adds trainable LoRA
parameters to selected attention projections and optimizes those adapters.

## Dataset

The original lab uses only `train[:100]` from OpenHermes-2.5. This is useful for
demonstrating the training pipeline, but it is **not a meaningful benchmark or
domain-specific fine-tune**.

For a serious portfolio experiment, replace it with a curated dataset and
evaluate against a held-out set.

## Run

Requires a compatible NVIDIA CUDA environment.

```bash
pip install unsloth datasets trl transformers torch
python train.py --epochs 3
```

The adapter is written to `outputs/lora_adapter/`.

## Limitations

- GPU required.
- The 100-example default is intentionally tiny.
- No benchmark score is claimed.
- Generated checkpoints are ignored by Git.
