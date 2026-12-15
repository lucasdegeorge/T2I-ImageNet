"""Quantile bins of the MIRO reward scores, needed to train MIRO models (``data.bins_root_dir``).

Pool both datasets (normal and CutMix), as during training:
    python scripts/data/build_coherence_bins.py --root /data/imagenet_512_miro/normal \
        --root /data/imagenet_512_miro/cutmix --out_dir /data/imagenet_512_miro/cutmix --num_bins 16
"""

import argparse
import json
import random
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from t2i_imagenet.data.coherence_bins import coherence_bins_cache_filename, compute_bins  # noqa: E402

REWARD_KEYS = ["clip_score", "aesthetic_score", "image_reward_score", "pick_a_score_score",
               "hpsv2_score", "vqa_score", "sciscore_score"]


def read_scores(args):
    tar_path, keys, samples_per_tar, seed = args
    out = {k: [] for k in keys}
    with tarfile.open(tar_path) as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".json")]
        if samples_per_tar < len(members):
            members = random.Random(seed).sample(members, samples_per_tar)
        for m in members:
            meta = json.loads(tf.extractfile(m).read())
            for k in keys:
                if isinstance(meta.get(k), (int, float)):
                    out[k].append(float(meta[k]))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", action="append", required=True, help="folder of shards (repeatable)")
    parser.add_argument("--out_dir", default=None, help="where to write the cache (default: first --root)")
    parser.add_argument("--scores", nargs="+", default=REWARD_KEYS)
    parser.add_argument("--num_bins", type=int, default=16)
    parser.add_argument("--max_samples", type=int, default=100_000)
    parser.add_argument("--num_workers", type=int, default=16)
    args = parser.parse_args()

    tars = sorted(t for r in args.root for t in Path(r).glob("*.tar"))
    per_tar = max(1, args.max_samples // len(tars) + 1)
    values = {k: [] for k in args.scores}
    with ProcessPoolExecutor(args.num_workers) as pool:
        for res in pool.map(read_scores, [(t, args.scores, per_tar, 42 + i) for i, t in enumerate(tars)]):
            for k in args.scores:
                values[k] += res[k]

    bins = {}
    for k, v in values.items():
        b = compute_bins(torch.tensor(v), args.num_bins) if v else None
        if b is None:
            raise ValueError(f"No values found for {k}")
        bins[k] = b.tolist()
        print(f"{k}: {len(v)} values, {len(b)} edges")
    out = Path(args.out_dir or args.root[0]) / coherence_bins_cache_filename(args.scores, args.num_bins, 0.0)
    with open(out, "w") as f:
        json.dump(bins, f)
    print(f"Saved {out}")
