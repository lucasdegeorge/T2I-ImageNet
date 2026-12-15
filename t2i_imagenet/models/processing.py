"""Text encoding, latent (de)normalization, training-time noising (incl. CutMix) and the Euler sampler.

Flow-matching convention: ``x_t = t * x_clean + (1 - t) * noise``, so ``t = 0`` is pure noise,
``t = 1`` is the clean latent and the network predicts the velocity ``x_clean - noise``.
"""

import torch
import torch.nn as nn
from tqdm import tqdm

# Per-channel statistics of SD-VAE latents of ImageNet, mapping latents to ~[-1, 1].
SD_VAE_CHANNEL_MEAN = torch.tensor([0.9844, -0.4782, 0.3184, 0.5426])
SD_VAE_CHANNEL_STD = torch.tensor([4.8015, 5.3559, 3.9480, 3.9715])


def _latent_scale_bias():
    scale = (0.5 / SD_VAE_CHANNEL_STD)[None, :, None, None]
    bias = -SD_VAE_CHANNEL_MEAN[None, :, None, None] * scale
    return scale, bias


class T5TextPreprocessing(nn.Module):
    """Encodes prompts with Flan-T5-XL (the text encoder used to precompute the training embeddings)."""

    def __init__(self, model_name: str = "google/flan-t5-xl"):
        super().__init__()
        from transformers import T5EncoderModel, T5Tokenizer

        self.t5_tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.t5_encoder = T5EncoderModel.from_pretrained(model_name, low_cpu_mem_usage=True).eval()
        self.t5_encoder.requires_grad_(False)

    @torch.no_grad()
    def forward(self, text, max_text_embedding_tokens=256, device=torch.device("cpu")):
        input_ids = self.t5_tokenizer(
            text,
            return_tensors="pt",
            max_length=max_text_embedding_tokens,
            padding="max_length",
            truncation=True,
        ).input_ids.to(device)
        embeddings = self.t5_encoder(input_ids).last_hidden_state
        lengths = (input_ids != 0).sum(dim=1, keepdim=True)
        masks = torch.arange(max_text_embedding_tokens, device=device)[None, :] < lengths
        return embeddings, masks


class SD15LatentPreprocessing(nn.Module):
    """Normalizes raw SD-VAE latents per channel."""

    def __init__(self):
        super().__init__()
        scale, bias = _latent_scale_bias()
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    @torch.no_grad()
    def forward(self, x):
        return x * self.scale + self.bias


class SD15LatentPostprocessing(nn.Module):
    """Un-normalizes latents and decodes them with ``stabilityai/sd-vae-ft-ema`` to images in [0, 1]."""

    def __init__(self, vae_name: str = "stabilityai/sd-vae-ft-ema"):
        super().__init__()
        from diffusers import AutoencoderKL

        self.vae = AutoencoderKL.from_pretrained(vae_name, use_safetensors=True).eval()
        self.vae.requires_grad_(False)
        scale, bias = _latent_scale_bias()
        self.register_buffer("scale", scale)
        self.register_buffer("bias", bias)

    @torch.no_grad()
    def forward(self, x):
        x = self.vae.decode(((x - self.bias) / self.scale).to(self.vae.dtype)).sample
        return x.clamp(-1, 1) * 0.5 + 0.5


class TrainPreprocessing(nn.Module):
    """Samples logit-normal timesteps, normalizes latents and, when given a ``(normal_batch,
    cutmix_batch)`` pair, applies the threshold-gated CutMix sampling of the paper.

    A sample is swapped for its CutMix counterpart iff ``t <= time_threshold_for_cutmix`` (noisy end
    of the path, where the composition boundaries are hidden by the noise) and with probability
    ``do_cutmix_above_threshold_proba``. Image, text embedding, mask and reward scores are swapped together.
    """

    def __init__(self, time_threshold_for_cutmix: float = 0.6, do_cutmix_above_threshold_proba: float = 0.25,
                 clip_max: float = 1 - 1e-6):
        super().__init__()
        self.image_preprocessing = SD15LatentPreprocessing()
        self.time_threshold_for_cutmix = time_threshold_for_cutmix
        self.do_cutmix_above_threshold_proba = do_cutmix_above_threshold_proba
        self.clip_max = clip_max

    def _sample_timesteps(self, n, device, dtype):
        t = torch.sigmoid(torch.normal(mean=0.0, std=1.0, size=(n,), device=device, dtype=dtype))
        return torch.clamp(t, max=self.clip_max)

    @torch.no_grad()
    def forward(self, batch):
        if not isinstance(batch, (list, tuple)):  # no CutMix
            ref = batch["clean_imgs"]
            batch["timesteps"] = self._sample_timesteps(len(ref), ref.device, ref.dtype)
            batch["clean_imgs"] = self.image_preprocessing(ref)
            return batch

        normal, cutmix = batch
        ref = normal["clean_imgs"]
        n, device, dtype = len(ref), ref.device, ref.dtype
        timesteps = self._sample_timesteps(n, device, dtype)
        mix = (timesteps <= self.time_threshold_for_cutmix) & (
            torch.rand(n, device=device, dtype=dtype) <= self.do_cutmix_above_threshold_proba
        )
        out = {
            "timesteps": timesteps,
            "clean_imgs": torch.where(
                mix[:, None, None, None],
                self.image_preprocessing(cutmix["clean_imgs"]),
                self.image_preprocessing(normal["clean_imgs"]),
            ),
            "conditions": torch.where(mix[:, None, None], cutmix["conditions"], normal["conditions"]),
            "masks": torch.where(mix[:, None], cutmix["masks"], normal["masks"]),
        }
        for key, value in normal.items():
            if key not in out:
                out[key] = torch.where(mix, cutmix[key], value) if key.endswith("_reward") else value
        return out


def add_noise(clean_imgs, timesteps, generator=None):
    """Linear interpolation path. Returns the noisy input and the target velocity."""
    noise = torch.randn(*clean_imgs.shape, generator=generator, device=clean_imgs.device, dtype=clean_imgs.dtype)
    t = timesteps.view(-1, 1, 1, 1)
    return t * clean_imgs + (1 - t) * noise, clean_imgs - noise


@torch.no_grad()
def euler_sample(model, conditions, null_conditions, x_t, num_sampling_steps=50, cfg=10.0, progress=True):
    """Euler ODE integration from noise (t=0) to data (t=1) with classifier-free guidance.

    ``conditions`` / ``null_conditions``: dicts merged into the network batch (``conditions``,
    ``masks`` and optional ``{key}_reward``). The network runs under bf16 autocast.
    """
    batch_size, dtype, device = x_t.shape[0], x_t.dtype, x_t.device
    step_size = 1.0 / num_sampling_steps
    fp16 = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    with torch.amp.autocast(device_type=device.type, dtype=torch.float16 if fp16 else torch.bfloat16):
        for step in tqdm(range(num_sampling_steps), disable=not progress):
            t = torch.tensor([step / num_sampling_steps] * batch_size, device=device, dtype=dtype)
            v_cond = model({"noisy_imgs": x_t, "timesteps": t, **conditions})["out"]
            v_uncond = model({"noisy_imgs": x_t, "timesteps": t, **null_conditions})["out"]
            x_t = x_t + step_size * (v_uncond + cfg * (v_cond - v_uncond))
    return x_t.to(dtype)
