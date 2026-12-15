"""WebDataset datamodule for precomputed SD-VAE latents + Flan-T5-XL caption embeddings.

Each sample of a shard must contain ``vae_embeddings_mean_{img_size}.npy``,
``vae_embeddings_std_{img_size}.npy`` and ``flan_t5_xl_embeddings.npy`` (and a ``json`` with the
reward scores for MIRO training). This is the format of the HuggingFace datasets
``arijitghosh/T2I-ImageNet-Normal`` and ``arijitghosh/T2I-ImageNet-CutMix`` (256 latents) and of the
outputs of ``scripts/data/create_wds.py``.

Shards are given as a local directory, a webdataset URL pattern, or ``hf://datasets/<repo_id>``
(streamed from the Hub with curl). Several sources can be separated by spaces.
"""

import os
import random
from functools import partial
from glob import glob

import lightning.pytorch as L
import numpy as np
import torch
import torch.distributed as dist
import webdataset as wds

from t2i_imagenet.data.coherence_bins import apply_coherence_binning, load_coherence_bins


def _world_size():
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def resolve_shards(sources: str):
    urls = []
    for src in sources.split(" "):
        if src.startswith("hf://datasets/"):
            from huggingface_hub import HfApi

            repo_id = src[len("hf://datasets/"):]
            files = sorted(f for f in HfApi().list_repo_files(repo_id, repo_type="dataset") if f.endswith(".tar"))
            base = f"https://huggingface.co/datasets/{repo_id}/resolve/main"
            urls += [f"pipe:curl -s -L --http1.1 --retry 10 --retry-all-errors {base}/{f}" for f in files]
        elif os.path.isdir(src):
            urls += sorted(glob(os.path.join(src, "*.tar")))
        else:
            urls += list(wds.shardlists.expand_urls(src))
    random.seed(3407)
    random.shuffle(urls)
    return urls


def text_cond_collate_fn(batch, max_text_embedding_tokens=256, embedding_size=2048, reward_keys=()):
    latents, conditions, masks, *rewards = zip(*batch)
    out = {
        "clean_imgs": torch.as_tensor(np.stack(latents), dtype=torch.float).contiguous(),
        "conditions": torch.nested.nested_tensor(list(conditions), dtype=torch.float)
        .to_padded_tensor(0.0, output_size=(len(conditions), max_text_embedding_tokens, embedding_size))
        .contiguous(),
        "masks": torch.stack(masks).contiguous(),
    }
    for key, values in zip(reward_keys, rewards):
        out[f"{key}_reward"] = torch.tensor(values, dtype=torch.float).contiguous()
    return out


class TextLatentDataModule(L.LightningDataModule):
    """Text-conditional latent training, optionally with a second CutMix stream and MIRO rewards.

    :param train_shards: shards of the original (TA) dataset.
    :param cutmix_shards: shards of the CutMix (IA) dataset. If set, ``train_dataloader`` returns two
        loaders and ``TrainPreprocessing`` mixes them per sample.
    :param train_dataset_size: number of samples per epoch (sets the epoch length).
    :param img_size: resolution of the precomputed latents (256 or 512).
    :param reward_keys: MIRO reward scores read from each sample's json (quantile-binned with the
        cache in ``bins_root_dir``, see ``scripts/data/build_coherence_bins.py``).
    """

    def __init__(
        self,
        train_shards: str,
        cutmix_shards: str = None,
        train_dataset_size: int = 1281167,
        cutmix_dataset_size: int = None,
        batch_size: int = 64,
        num_workers: int = 8,
        img_size: int = 256,
        text_embeddings_prefix: str = "flan_t5_xl",
        max_text_embedding_tokens: int = 256,
        embedding_size: int = 2048,
        buffer_size: int = 1000,
        reward_keys: list = None,
        bins_root_dir: str = None,
        num_bins: int = 16,
        bin_strategy: str = "quantile",
    ):
        super().__init__()
        self.train_shards = train_shards
        self.cutmix_shards = cutmix_shards
        self.train_dataset_size = train_dataset_size
        self.cutmix_dataset_size = cutmix_dataset_size or train_dataset_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.max_text_embedding_tokens = max_text_embedding_tokens
        self.buffer_size = buffer_size
        self.reward_keys = list(reward_keys) if reward_keys else []
        self.num_bins = num_bins
        self.tar_keys = [
            f"vae_embeddings_mean_{img_size}.npy",
            f"vae_embeddings_std_{img_size}.npy",
            f"{text_embeddings_prefix}_embeddings.npy",
        ] + (["json"] if self.reward_keys else [])
        self.collate_fn = partial(
            text_cond_collate_fn,
            max_text_embedding_tokens=max_text_embedding_tokens,
            embedding_size=embedding_size,
            reward_keys=self.reward_keys,
        )
        self.bins = None
        if self.reward_keys:
            root = bins_root_dir or train_shards.split(" ")[0]
            self.bins = load_coherence_bins(root, self.reward_keys, num_bins, 0.0, bin_strategy)

    def _transform(self, data):
        mean, std, text, *meta = data
        latent = mean + np.random.randn(*std.shape) * std  # sample from the VAE posterior
        condition = text[: self.max_text_embedding_tokens]
        mask = torch.arange(self.max_text_embedding_tokens) < len(condition)
        rewards = []
        if self.reward_keys:
            for key in self.reward_keys:
                raw = meta[0].get(key)
                rewards.append(
                    float("nan") if raw is None
                    else apply_coherence_binning(float(raw), self.bins[key], self.num_bins)
                )
        return (latent, condition, mask, *rewards)

    def _make_dataset(self, shards):
        return (
            wds.WebDataset(
                resolve_shards(shards),
                shardshuffle=1,
                nodesplitter=wds.split_by_node,
                workersplitter=wds.split_by_worker,
                handler=wds.warn_and_continue,  # skip unreadable shards/samples instead of crashing
            )
            .decode(handler=wds.warn_and_continue)
            .shuffle(self.buffer_size)
            .to_tuple(*self.tar_keys)
            .map(self._transform, handler=wds.warn_and_continue)
            .batched(self.batch_size, collation_fn=self.collate_fn, partial=False)
        )

    def _make_loader(self, dataset, dataset_size):
        steps = dataset_size // (self.batch_size * _world_size())
        return (
            wds.WebLoader(dataset, num_workers=self.num_workers, batch_size=None,
                          persistent_workers=self.num_workers > 0)
            .with_length(steps)
            .with_epoch(steps)
        )

    def setup(self, stage=None):
        self.train_dataset = self._make_dataset(self.train_shards)
        self.cutmix_dataset = self._make_dataset(self.cutmix_shards) if self.cutmix_shards else None

    def train_dataloader(self):
        loader = self._make_loader(self.train_dataset, self.train_dataset_size)
        if self.cutmix_dataset is None:
            return loader
        return [loader, self._make_loader(self.cutmix_dataset, self.cutmix_dataset_size)]
