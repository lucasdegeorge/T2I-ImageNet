"""Write the MIRO reward scores (per-shard CSVs produced by the MIRO repo, see README.md) into the
``json`` member of each sample. All other members are copied unchanged.

    python scripts/data/merge_rewards.py --src /data/imagenet_512/normal --csv_dir /data/imagenet_512/normal/scores \
        --dest /data/imagenet_512_miro/normal
"""

import argparse
import csv
import io
import json
import tarfile
from pathlib import Path

from tqdm import tqdm


def read_scores(csv_file):
    with open(csv_file, newline="") as f:
        return {row.pop("key"): {k: float(v) for k, v in row.items() if v != ""} for row in csv.DictReader(f)}


def merge(tar_path, csv_file, dest):
    scores = read_scores(csv_file)
    keys, keys_with_json = set(), set()
    with tarfile.open(tar_path) as src, tarfile.open(dest, "w") as dst:
        for member in src.getmembers():
            if not member.isfile():
                continue
            data = src.extractfile(member).read()
            key = member.name.split(".", 1)[0]
            keys.add(key)
            if member.name.endswith(".json"):
                keys_with_json.add(key)
                data = json.dumps({**json.loads(data), **scores.get(key, {})}).encode()
                member.size = len(data)
            dst.addfile(member, io.BytesIO(data))
        for key in sorted(keys - keys_with_json):
            data = json.dumps(scores.get(key, {})).encode()
            info = tarfile.TarInfo(f"{key}.json")
            info.size = len(data)
            dst.addfile(info, io.BytesIO(data))
    return len(keys), sum(k in scores for k in keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="folder of .tar shards")
    parser.add_argument("--csv_dir", help="folder of <shard>_scores.csv files (default: <src>/scores)")
    parser.add_argument("--dest", required=True)
    args = parser.parse_args()

    csv_dir = Path(args.csv_dir or Path(args.src) / "scores")
    Path(args.dest).mkdir(parents=True, exist_ok=True)
    for tar_path in tqdm(sorted(Path(args.src).glob("*.tar"))):
        n, scored = merge(tar_path, csv_dir / f"{tar_path.stem}_scores.csv", Path(args.dest) / tar_path.name)
        if scored < n:
            print(f"warning: {tar_path.name}: {n - scored}/{n} samples without scores")
