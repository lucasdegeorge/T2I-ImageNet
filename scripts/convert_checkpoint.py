"""Convert a Lightning training checkpoint into a HuggingFace-style model folder
(``config.json`` + ``model.safetensors`` with the EMA weights) loadable with
``T2IPipeline.from_pretrained``, and optionally push it to the Hub.

    python scripts/convert_checkpoint.py --ckpt outputs/sit_L_256_cutmix/checkpoints/last.ckpt --out sit_L_256
    python scripts/convert_checkpoint.py --ckpt ... --out ... --push_to_hub <user>/<repo>
"""

import argparse
import json
import os
import re
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from t2i_imagenet.models.dit import DiTTextCond  # noqa: E402
from t2i_imagenet.pipeline import extract_ema_state_dict  # noqa: E402


def infer_config(state_dict, num_heads=16):
    """Recovers the ``DiTTextCond`` arguments from the weights."""
    embed_dim = state_dict["position_embedding"].shape[-1]
    num_patches = state_dict["position_embedding"].shape[1]
    in_channels = 4
    patch_size = int((state_dict["patch_embedding.1.weight"].shape[1] // in_channels) ** 0.5)
    count = lambda pattern: len({m.group(1) for k in state_dict if (m := re.match(pattern, k))})
    num_registers = state_dict["text_embedder.text_register_block.text_register_concater.tokens"].shape[1]
    config = dict(
        num_blocks=count(r"blocks\.(\d+)\."),
        embed_dim=embed_dim,
        num_heads=num_heads,
        patch_size=patch_size,
        in_channels=in_channels,
        resolution=int(num_patches**0.5) * patch_size,
        num_text_refine_blocks=count(r"text_refine_blocks\.(\d+)\."),
        num_text_tokens_per_sample=state_dict["text_pos_embedding"].shape[1] - num_registers,
        num_text_registers=num_registers,
        text_embedding_dim=state_dict["text_embedder.projection.weight"].shape[1],
    )
    reward_keys = list(dict.fromkeys(  # keeps the training order (it sets the reward token positions)
        m.group(1) for k in state_dict if (m := re.match(r"reward_embedder\.reward_embedders\.(\w+?)\.", k))
    ))
    if reward_keys:
        config["reward_keys"] = reward_keys
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Lightning checkpoint")
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--push_to_hub", default=None, help="Optional HF repo id to upload the folder to")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    state_dict = extract_ema_state_dict(ckpt["state_dict"])
    config = infer_config(state_dict, args.num_heads)

    network = DiTTextCond(**config)  # checks that the weights match the inferred architecture
    network.load_state_dict(state_dict, strict=True)
    os.makedirs(args.out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in network.state_dict().items()}, os.path.join(args.out, "model.safetensors"))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    n_params = sum(p.numel() for p in network.parameters()) / 1e6
    print(f"Saved {args.out} ({n_params:.0f}M parameters, step {ckpt.get('global_step')}): {config}")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push_to_hub, exist_ok=True)
        api.upload_folder(folder_path=args.out, repo_id=args.push_to_hub)
        print(f"Uploaded to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
