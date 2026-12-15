# Data pipeline

Training shards contain, for each sample: `jpg`, `txt` (long caption), `json` (metadata + MIRO reward
scores), `flan_t5_xl_embeddings.npy` and `vae_embeddings_{mean,std}_{256,512}.npy` (SD-VAE `stabilityai/sd-vae-ft-ema`).

The HF datasets [`arijitghosh/T2I-ImageNet-Normal`](https://huggingface.co/datasets/arijitghosh/T2I-ImageNet-Normal)
and [`arijitghosh/T2I-ImageNet-CutMix`](https://huggingface.co/datasets/arijitghosh/T2I-ImageNet-CutMix) already
have everything except the 512 latents, the `json` and the reward scores. You can start from them
(step 4) or rebuild everything from ImageNet (steps 1 to 4).

## 1. CutMix images (image augmentation)

From an image folder with one subfolder per class (e.g. ImageNet `train/`):

```bash
python scripts/data/cutmix.py --input_dir /data/imagenet/train --out_dir /data/imagenet_cutmix \
    --base_image_size 256 --setting 5 --dataset_times 1 --img_extension JPEG
```

`--setting 5` is CM<sup>all</sup> (uniform mix of the 1/2, 1/4, 1/9 and 1/16 settings), used for all our models.

## 2. Long captions (text augmentation)

Captions every image of a folder with LLaVA (`llava-hf/llama3-llava-next-8b-hf`, prompt "Describe this image")
and writes a `name<TAB>caption` tsv file. Run it on ImageNet and on the CutMix images:

```bash
python scripts/data/caption.py --image_dir /data/imagenet/train --res_file /data/imagenet/captions.tsv --batch_size 32
```

## 3. Shards with text embeddings and latents

```bash
python scripts/data/create_wds.py --images /data/imagenet/train --captions /data/imagenet/captions.tsv \
    --dest /data/imagenet_wds/normal --vae_sizes 256 512
```

## 4. 512 latents from the HF datasets

`create_wds.py` also completes existing shards: it keeps everything and only computes what is missing
(here the 512 latents and the `json`). Use `--shard_range` to split the work across GPUs/jobs:

```bash
for name in Normal CutMix; do
  python scripts/data/create_wds.py --shards hf://datasets/arijitghosh/T2I-ImageNet-$name \
      --dest /data/imagenet_512/${name,,} --vae_sizes 512 --shard_range 0-1281
done
```

This is enough to train `sit_L_512_cutmix`.

## 5. MIRO reward scores (for `sit_H_512_cutmiro`)

The 7 reward scores (CLIP, Aesthetic, ImageReward, PickScore, HPSv2, VQAScore, SciScore) are computed with
the [MIRO](https://github.com/nicolas-dufour/miro) preprocessing script. Install MIRO following its README
(`uv sync --extra train`, plus the separate VQA environment described there), then for each dataset:

```bash
SRC=/data/imagenet_512/normal
# 6 reward scores -> $SRC/scores/<shard>_scores.csv
python miro/data/preprocess_data.py --stage rewards --src $SRC --csv_dir $SRC/scores --no_synthetic
# VQAScore (run in MIRO's VQA environment), added to the same csv files
python miro/data/preprocess_data.py --stage vqa --src $SRC --csv_dir $SRC/scores --no_synthetic
# write the scores into the json of each sample
python scripts/data/merge_rewards.py --src $SRC --csv_dir $SRC/scores --dest /data/imagenet_512_miro/normal
```

Both scripts accept `--shard_range start-end` (MIRO) to parallelize. Finally, compute the quantile bins
of the scores over both datasets (the model is conditioned on quantile ranks in [0, 1]):

```bash
python scripts/data/build_coherence_bins.py --root /data/imagenet_512_miro/normal \
    --root /data/imagenet_512_miro/cutmix --out_dir /data/imagenet_512_miro/cutmix --num_bins 16
```

and train with `data.bins_root_dir=/data/imagenet_512_miro/cutmix`.
