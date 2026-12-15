"""Generate images from prompts.

    python scripts/generate.py --model Lucasdegeorge/T2I-ImageNet-SiT-H-512 --prompt "A long detailed prompt..."
    python scripts/generate.py --model Lucasdegeorge/T2I-ImageNet-SiT-H-512 --prompt_file prompts.txt --out samples
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from t2i_imagenet import T2IPipeline  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Lucasdegeorge/T2I-ImageNet-SiT-H-512", help="HF repo id or local folder")
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--prompt_file", help="text file with one prompt per line")
    parser.add_argument("--out", default="samples")
    parser.add_argument("--cfg", type=float, default=10.0)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    prompts = list(args.prompt)
    if args.prompt_file:
        with open(args.prompt_file) as f:
            prompts += [line.strip() for line in f if line.strip()]
    assert prompts, "Give --prompt and/or --prompt_file"

    pipe = T2IPipeline.from_pretrained(args.model).to("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=pipe.device).manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    for i in range(0, len(prompts), args.batch_size):
        images = pipe(prompts[i:i + args.batch_size], cfg=args.cfg, num_steps=args.steps, generator=generator)
        for j, image in enumerate(images):
            image.save(os.path.join(args.out, f"{i + j:05d}.png"))
    print(f"Saved {len(prompts)} images to {args.out}")
