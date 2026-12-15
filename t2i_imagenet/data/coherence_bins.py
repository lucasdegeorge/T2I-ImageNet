"""Quantile binning of MIRO reward scores (from the official MIRO repo).

Each raw reward score is mapped to its quantile rank in [0, 1] over the training distribution, so a
target of 1.0 at inference means "top of the training distribution" for that reward.
The bin edges are precomputed with ``scripts/data/build_coherence_bins.py``.
"""

import json
from pathlib import Path

import torch


def compute_bins(values: torch.Tensor, num_bins: int, strategy: str = "quantile"):
    unique_values = torch.unique(values)
    if strategy == "uniform" or len(unique_values) < num_bins + 1:
        bins = torch.linspace(unique_values.min().item(), unique_values.max().item(), num_bins + 1)
    elif strategy == "quantile":
        bins = torch.quantile(unique_values, q=torch.linspace(0, 1, num_bins + 1))
    else:
        raise ValueError(f"Invalid strategy: {strategy!r}")
    bins[0], bins[-1] = 0.0, 1.0
    bins = torch.unique(bins)
    return bins if len(bins) >= 2 else None


def coherence_bins_cache_filename(reward_keys, num_bins, synthetic_prob=0.0, strategy="quantile"):
    scores_str = "-".join(sorted(reward_keys))
    strategy_str = "" if strategy == "quantile" else f"strategy_{strategy}_"
    return f"coherence_bins_{num_bins}_bins_{scores_str}_{strategy_str}synthetic_prob_{synthetic_prob}.json"


def load_coherence_bins(root_dir, reward_keys, num_bins, synthetic_prob=0.0, strategy="quantile"):
    cache_path = Path(root_dir) / coherence_bins_cache_filename(reward_keys, num_bins, synthetic_prob, strategy)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Coherence-bins cache not found at {cache_path}. Build it with scripts/data/build_coherence_bins.py"
        )
    with open(cache_path) as f:
        bins = json.load(f)
    missing = set(reward_keys) - set(bins)
    if missing:
        raise ValueError(f"{cache_path} is missing reward keys {sorted(missing)}")
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in bins.items()}


def apply_coherence_binning(raw_value: float, bins: torch.Tensor, num_bins: int) -> float:
    bucket = torch.bucketize(torch.tensor(raw_value, dtype=torch.float32), bins).item()
    return max(0, bucket - 1) / (num_bins - 1)
