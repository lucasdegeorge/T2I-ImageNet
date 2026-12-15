"""Create (or complete) training webdataset shards.

Every output sample contains: ``jpg``, ``txt`` (caption), ``json`` (metadata, receives the MIRO reward
scores later), ``flan_t5_xl_embeddings.npy`` and ``vae_embeddings_{mean,std}_{size}.npy`` for each
requested size (SD-VAE ``stabilityai/sd-vae-ft-ema``, resize + center crop).

From raw images and a captions file (output of caption.py):
    python scripts/data/create_wds.py --images /data/imagenet/train --captions captions.tsv \
        --dest /data/imagenet_wds --vae_sizes 256 512

From existing shards, e.g. the HF datasets (keeps everything, only computes what is missing):
    python scripts/data/create_wds.py --shards hf://datasets/arijitghosh/T2I-ImageNet-Normal \
        --dest /data/imagenet_512/normal --vae_sizes 512 --shard_range 0-99
"""

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import webdataset as wds
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from t2i_imagenet.data.datamodule import resolve_shards  # noqa: E402

IMG_EXTENSIONS = (".JPEG", ".jpeg", ".jpg", ".png")


class Encoder:
    def __init__(self, vae_sizes, device, text_encoder="google/flan-t5-xl", vae="stabilityai/sd-vae-ft-ema"):
        from diffusers import AutoencoderKL
        from transformers import T5EncoderModel, T5Tokenizer

        self.device = device
        self.tokenizer = T5Tokenizer.from_pretrained(text_encoder)
        self.t5 = T5EncoderModel.from_pretrained(text_encoder).to(device).eval()
        self.vae = AutoencoderKL.from_pretrained(vae).to(device).eval()
        self.transforms = {
            s: transforms.Compose([
                transforms.Resize(s),
                transforms.CenterCrop(s),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ])
            for s in vae_sizes
        }

    @torch.no_grad()
    def text(self, caption):
        ids = self.tokenizer(caption, return_tensors="pt", truncation=True, max_length=256).input_ids
        return self.t5(ids.to(self.device)).last_hidden_state[0].float().cpu().numpy()

    @torch.no_grad()
    def latents(self, images, size):
        x = torch.stack([self.transforms[size](img) for img in images]).to(self.device)
        dist = self.vae.encode(x).latent_dist
        return dist.mean.float().cpu().numpy(), dist.std.float().cpu().numpy()


def complete_samples(samples, encoder, vae_sizes):
    """Adds the missing json / text embeddings / latents to a list of sample dicts (bytes values)."""
    for s in samples:
        s.setdefault("json", json.dumps({"key": s["__key__"]}).encode())
        if "flan_t5_xl_embeddings.npy" not in s:
            caption = s["txt"].decode() if isinstance(s["txt"], bytes) else s["txt"]
            s["flan_t5_xl_embeddings.npy"] = encoder.text(caption)
    for size in vae_sizes:
        todo = [s for s in samples if f"vae_embeddings_mean_{size}.npy" not in s]
        if todo:
            images = [Image.open(io.BytesIO(s["jpg"])).convert("RGB") for s in todo]
            means, stds = encoder.latents(images, size)
            for s, m, st in zip(todo, means, stds):
                s[f"vae_embeddings_mean_{size}.npy"], s[f"vae_embeddings_std_{size}.npy"] = m, st
    return samples


def write_shard(path, samples):
    with wds.TarWriter(str(path)) as sink:
        for s in samples:
            sink.write(s)


def batched(iterable, n):
    batch = []
    for x in iterable:
        batch.append(x)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def from_shards(args, encoder):
    urls = sorted(resolve_shards(args.shards), key=lambda u: Path(u.split(" ")[-1]).name)
    start, end = map(int, args.shard_range.split("-")) if args.shard_range else (0, len(urls) - 1)
    for url in urls[start:end + 1]:
        out = Path(args.dest) / Path(url.split(" ")[-1]).name
        if out.exists():
            continue
        samples = []
        for raw in wds.WebDataset(url, shardshuffle=False):
            sample = {k: v for k, v in raw.items() if not k.startswith("__") or k == "__key__"}
            for k in list(sample):
                if k.endswith(".npy"):
                    sample[k] = np.load(io.BytesIO(sample[k]))
            samples.append(sample)
        for batch in batched(samples, args.batch_size):
            complete_samples(batch, encoder, args.vae_sizes)
        write_shard(out, samples)
        print(f"{out}: {len(samples)} samples")


def from_images(args, encoder):
    with open(args.captions) as f:
        captions = {Path(row[0]).stem: row[1] for row in csv.reader(f, delimiter="\t") if len(row) >= 2}
    paths = sorted(p for p in Path(args.images).rglob("*") if p.suffix in IMG_EXTENSIONS and p.stem in captions)
    print(f"{len(paths)} captioned images")
    for shard_idx, shard_paths in enumerate(batched(paths, args.samples_per_shard)):
        out = Path(args.dest) / f"{shard_idx:04d}.tar"
        if out.exists():
            continue
        samples = [{"__key__": p.stem, "jpg": p.read_bytes(), "txt": captions[p.stem].encode()} for p in shard_paths]
        for batch in tqdm(list(batched(samples, args.batch_size)), desc=out.name):
            complete_samples(batch, encoder, args.vae_sizes)
        write_shard(out, samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", help="folder of images (searched recursively)")
    parser.add_argument("--captions", help="tsv file 'image_name<TAB>caption' (output of caption.py)")
    parser.add_argument("--shards", help="existing shards: folder, URL pattern or hf://datasets/<repo_id>")
    parser.add_argument("--dest", required=True)
    parser.add_argument("--vae_sizes", type=int, nargs="+", default=[256])
    parser.add_argument("--samples_per_shard", type=int, default=1000)
    parser.add_argument("--shard_range", help="'start-end' (inclusive) subset of --shards, to parallelize")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    assert bool(args.shards) != bool(args.images and args.captions), "Use either --shards or --images + --captions"

    os.makedirs(args.dest, exist_ok=True)
    encoder = Encoder(args.vae_sizes, "cuda" if torch.cuda.is_available() else "cpu")
    from_shards(args, encoder) if args.shards else from_images(args, encoder)
