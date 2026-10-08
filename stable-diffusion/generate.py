import argparse
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline


DEFAULT_PROMPTS = [
    "A serene mountain landscape at sunset, photorealistic, 4k",
    "A futuristic city with flying cars, neon lights, cyberpunk style",
    "A cat wearing a spacesuit floating in space, digital art",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Stable Diffusion images.")
    parser.add_argument("--model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Loading {args.model} on {device}...")
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model,
        torch_dtype=dtype,
    ).to(device)

    negative_prompt = "blurry, low quality, distorted"

    for i, prompt in enumerate(DEFAULT_PROMPTS, start=1):
        generator = torch.Generator(device=device).manual_seed(args.seed)
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=args.size,
            width=args.size,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        ).images[0]

        path = output_dir / f"output_{i}.png"
        image.save(path)
        print(f"Saved {path}")

    # Guidance-scale comparison with a fixed prompt and seed.
    prompt = "A dragon breathing fire, fantasy art"
    for gs in (2.0, 7.5, 15.0):
        generator = torch.Generator(device=device).manual_seed(args.seed)
        image = pipe(
            prompt=prompt,
            height=args.size,
            width=args.size,
            num_inference_steps=25,
            guidance_scale=gs,
            generator=generator,
        ).images[0]
        path = output_dir / f"dragon_gs_{gs}.png"
        image.save(path)
        print(f"Saved {path} (guidance scale={gs})")


if __name__ == "__main__":
    main()
