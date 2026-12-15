"""Text-to-image inference with SiT-I models trained on ImageNet only.

    from t2i_imagenet import T2IPipeline
    pipe = T2IPipeline.from_pretrained("Lucasdegeorge/T2I-ImageNet-SiT-H-512").to("cuda")
    images = pipe("A long, detailed prompt ...", cfg=10.0, num_steps=50, seed=3407)
"""

import json
import os

import torch
import torch.nn as nn
from torchvision.transforms.functional import to_pil_image

from t2i_imagenet.models.dit import DiTTextCond
from t2i_imagenet.models.processing import SD15LatentPostprocessing, T5TextPreprocessing, euler_sample


def extract_ema_state_dict(lightning_state_dict):
    """Network EMA weights from a Lightning ``state_dict`` (handles ``torch.compile`` prefixes)."""
    prefix = "ema_network.ema_model."
    return {
        k[len(prefix):].replace("_orig_mod.", ""): v
        for k, v in lightning_state_dict.items()
        if k.startswith(prefix)
    }


class T2IPipeline(nn.Module):
    def __init__(self, network: DiTTextCond, text_encoder: str = "google/flan-t5-xl",
                 vae: str = "stabilityai/sd-vae-ft-ema"):
        super().__init__()
        self.network = network.eval().requires_grad_(False)
        self.text_preprocessing = T5TextPreprocessing(text_encoder)
        self.img_postprocessing = SD15LatentPostprocessing(vae)

    @classmethod
    def from_pretrained(cls, repo_id_or_path: str, **kwargs):
        """Load a model from the HuggingFace Hub (or a local folder) containing ``config.json``
        (``DiTTextCond`` arguments) and ``model.safetensors`` (EMA weights)."""
        from safetensors.torch import load_file

        if os.path.isdir(repo_id_or_path):
            config_path = os.path.join(repo_id_or_path, "config.json")
            weights_path = os.path.join(repo_id_or_path, "model.safetensors")
        else:
            from huggingface_hub import hf_hub_download

            config_path = hf_hub_download(repo_id_or_path, "config.json")
            weights_path = hf_hub_download(repo_id_or_path, "model.safetensors")
        with open(config_path) as f:
            config = json.load(f)
        network = DiTTextCond(**config)
        network.load_state_dict(load_file(weights_path))
        return cls(network, **kwargs)

    @classmethod
    def from_lightning_checkpoint(cls, ckpt_path: str, network_config: dict, **kwargs):
        """Load the EMA weights of a checkpoint saved by ``t2i_imagenet/train.py``."""
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
        network = DiTTextCond(**{**network_config, "null_token_path": None})
        network.load_state_dict(extract_ema_state_dict(state_dict))
        return cls(network, **kwargs)

    @property
    def device(self):
        return self.network.position_embedding.device

    @torch.no_grad()
    def encode_prompts(self, prompts, reward_targets=None, negative_reward_targets=None, reward_guidance=True):
        """Returns the conditional and unconditional network inputs for a list of prompts.

        For MIRO models the conditional branch asks for ``reward_targets`` (default: 1.0 = top of the
        training distribution for every reward) and the unconditional one for ``negative_reward_targets``
        (default 0.0). Pass e.g. ``reward_targets={"aesthetic_score": 0.5}`` to change one target, or
        ``reward_guidance=False`` to leave all rewards unconditioned (text guidance only).
        """
        reward_targets, negative_reward_targets = reward_targets or {}, negative_reward_targets or {}
        reward_keys = self.network.reward_keys or []
        unknown = (set(reward_targets) | set(negative_reward_targets)) - set(reward_keys)
        if unknown:
            raise ValueError(f"Unknown reward(s) {sorted(unknown)}. This model is conditioned on: {reward_keys or None}")
        batch_size, device = len(prompts), self.device
        null = self.network.null_condition
        conditions, masks = self.text_preprocessing(prompts, max_text_embedding_tokens=null.shape[0], device=device)
        cond = {"conditions": conditions, "masks": masks}
        uncond = {
            "conditions": null.unsqueeze(0).repeat(batch_size, 1, 1),
            "masks": torch.ones((batch_size, null.shape[0]), device=device, dtype=torch.bool),
        }
        for key in reward_keys if reward_guidance else []:
            pos, neg = float(reward_targets.get(key, 1.0)), float(negative_reward_targets.get(key, 0.0))
            cond[f"{key}_reward"] = torch.full((batch_size,), pos, device=device)
            uncond[f"{key}_reward"] = torch.full((batch_size,), neg, device=device)
        return cond, uncond

    @torch.no_grad()
    def __call__(self, prompts, cfg: float = 10.0, num_steps: int = 50, seed: int = None, generator=None,
                 reward_targets=None, negative_reward_targets=None, reward_guidance: bool = True, x_t=None,
                 output_type: str = "pil"):
        """Generate one image per prompt. ``output_type``: ``"pil"`` or ``"pt"`` (tensor in [0, 1])."""
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = list(prompts)
        if not prompts or num_steps < 1 or output_type not in ("pil", "pt"):
            raise ValueError("Expected at least one prompt, num_steps >= 1 and output_type 'pil' or 'pt'")
        device = self.device
        if generator is None and seed is not None:
            generator = torch.Generator(device=device).manual_seed(seed)
        cond, uncond = self.encode_prompts(prompts, reward_targets, negative_reward_targets, reward_guidance)
        shape = (len(prompts), self.network.in_channels, self.network.resolution, self.network.resolution)
        if x_t is None:
            noise_device = generator.device if generator is not None else device
            x_t = torch.randn(shape, generator=generator, device=noise_device)
        elif tuple(x_t.shape) != shape:
            raise ValueError(f"x_t must have shape {shape}, got {tuple(x_t.shape)}")
        x_t = x_t.to(device)
        latents = euler_sample(self.network, cond, uncond, x_t, num_sampling_steps=num_steps, cfg=cfg)
        images = self.img_postprocessing(latents)
        return [to_pil_image(img.float().cpu()) for img in images] if output_type == "pil" else images
