# Stable Diffusion Generation

A small inference experiment using a pretrained Stable Diffusion checkpoint.

## Experiment

The script:

1. Loads a pretrained Stable Diffusion pipeline.
2. Generates several fixed prompts.
3. Uses a fixed random seed for reproducibility.
4. Compares guidance scales `2.0`, `7.5`, and `15.0` with the same prompt.

The guidance-scale comparison is the main experiment: higher guidance can
increase prompt adherence, but very high values can also produce less natural
results.

## Run

A CUDA GPU is strongly recommended.

```bash
pip install -r requirements.txt
python generate.py
```

Images are written to `outputs/`, which is intentionally ignored by Git.

## Note

This is pretrained-model inference, not Stable Diffusion training.
