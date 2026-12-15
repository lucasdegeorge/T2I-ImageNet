<div align="center">

# How far can we go with ImageNet for Text-to-Image generation?

<a href="https://lucasdegeorge.github.io/" >Lucas Degeorge</a>, <a href="https://arijit-hub.github.io/" >Arijit Ghosh</a>, <a href="https://nicolas-dufour.github.io/" >Nicolas Dufour</a>, <a href="https://davidpicard.github.io/" >David Picard</a>, <a href="https://vicky.kalogeiton.info/" >Vicky Kalogeiton</a>

**TMLR 2026**

[Paper](https://arxiv.org/abs/2502.21318) | [Project page](https://lucasdegeorge.github.io/projects/t2i-imagenet/) | [Model (HF)](https://huggingface.co/Lucasdegeorge/T2I-ImageNet-SiT-H-512) | [Datasets (HF)](https://huggingface.co/arijitghosh/datasets)
</div>

![teaser](assets/teaser.png)

Text-to-image models are usually trained on billions of web images. We show that **ImageNet alone** (1.2M images), enhanced with long synthetic captions (**text augmentation**, TA) and **CutMix** compositions (**image augmentation**, IA), is enough to train competitive text-to-image models: our best model matches FLUX on GenEval (0.67) with 1/1000th of the training images and 3x to 10x fewer parameters.

This repo contains the code to use our models, retrain them, and rebuild the training data from ImageNet.

## Install

```bash
pip install -e .            # inference
pip install -e ".[train]"   # + training
```

Install the PyTorch build that matches your CUDA version first.

## Pretrained model

| Model | Params | Res. | Recipe | GenEval | HF Hub |
|---|---|---|---|---|---|
| SiT-I H | 1.2B | 512 | TA + CutMix + MIRO | 0.67 | [`Lucasdegeorge/T2I-ImageNet-SiT-H-512`](https://huggingface.co/Lucasdegeorge/T2I-ImageNet-SiT-H-512) |

```python
from t2i_imagenet import T2IPipeline

pipe = T2IPipeline.from_pretrained("Lucasdegeorge/T2I-ImageNet-SiT-H-512").to("cuda")
prompt = "A playful dolphin leaps gracefully out of the sparkling turquoise waters, its sleek, gray body arcing through the air before diving back into the waves with a splash. Nearby, a classic wooden sailboat glides smoothly across the ocean, its white sails billowing in the breeze."
images = pipe(prompt, cfg=10.0, num_steps=50, seed=3407)
images[0].save("dolphin.png")
```

Or from the command line: `python scripts/generate.py --model Lucasdegeorge/T2I-ImageNet-SiT-H-512 --prompt "..."`.

The settings above (50 Euler steps, CFG 10) are the ones used for the paper's evaluations. The model is conditioned on 7 reward scores ([MIRO](https://github.com/nicolas-dufour/miro)); by default all reward targets are set to 1 (best). You can change them, e.g. `pipe(prompt, reward_targets={"aesthetic_score": 0.5})`. Use `reward_guidance=False` to turn reward conditioning off.

The full pipeline needs about 11 GB of GPU memory, or 6 GB in half precision with `pipe.to("cuda", torch.bfloat16)`.

**Prompts.** The models are trained on long, detailed LLaVA captions only and work best with similar prompts (2 to 5 descriptive sentences). Short prompts work, but not as well. For benchmarks (GenEval, DPGBench) we rewrite the prompts into long captions with Gemma 3 12B (see Appendix of the paper).

## Datasets

The ImageNet training sets with our long captions (TA), precomputed Flan-T5-XL embeddings and SD-VAE latents (256), as webdataset shards:

- [`arijitghosh/T2I-ImageNet-Normal`](https://huggingface.co/datasets/arijitghosh/T2I-ImageNet-Normal): the 1.28M ImageNet training images
- [`arijitghosh/T2I-ImageNet-CutMix`](https://huggingface.co/datasets/arijitghosh/T2I-ImageNet-CutMix): 1.28M CutMix images (CM<sup>all</sup> setting)

To rebuild them from ImageNet (CutMix, captioning, embeddings), or to add 512 latents and the MIRO reward scores, see [`scripts/data/README.md`](scripts/data/README.md).

## Training

Training uses [Hydra](https://hydra.cc) and [Lightning](https://lightning.ai). One config per model is in [`t2i_imagenet/configs/experiment`](t2i_imagenet/configs/experiment):

| Experiment | Model | Data |
|---|---|---|
| `sit_L_256_cutmix` | SiT-I L, 256, TA + CutMix | streamed from the HF datasets, works out of the box |
| `sit_L_512_cutmix` | SiT-I L, 512, TA + CutMix | needs 512 latents |
| `sit_H_512_cutmiro` | SiT-I H, 512, TA + CutMix + MIRO | needs 512 latents + reward scores |

```bash
# SiT-I L at 256 from the HF datasets, on 8 GPUs (paper: 16 GPUs x 64 = 1024 images per batch)
python t2i_imagenet/train.py experiment=sit_L_256_cutmix num_gpus=8 data.batch_size=128

# 512 models: point the data to your local shards (see scripts/data/README.md)
python t2i_imagenet/train.py experiment=sit_H_512_cutmiro num_gpus=4 num_nodes=4 \
    data.train_shards=/data/imagenet_512_miro/normal data.cutmix_shards=/data/imagenet_512_miro/cutmix \
    data.bins_root_dir=/data/imagenet_512_miro/cutmix
```

Streaming from the Hub is convenient but slow for long runs: you can download the datasets with `huggingface-cli download --repo-type dataset arijitghosh/T2I-ImageNet-Normal --local-dir ...` and pass the folder to `data.train_shards`.

Checkpoints are saved every 25k steps in `outputs/<experiment>/checkpoints`. To use one with `T2IPipeline` (or push it to the Hub):

```bash
python scripts/convert_checkpoint.py --ckpt outputs/sit_L_256_cutmix/checkpoints/last.ckpt --out my_model
```

```python
pipe = T2IPipeline.from_pretrained("my_model").to("cuda")
```

**Recipe.** SiT-I is a DiT/SiT backbone adapted to text: Flan-T5-XL embeddings refined by 4 time-conditioned self-attention blocks, image tokens attending to [image; text] tokens, RMS QK-norm and SwiGLU. It is trained with flow matching (logit-normal timesteps, Euler sampler) in the latent space of the SD-VAE. CutMix images are only used when the noise hides their composition boundaries: a sample is replaced by a CutMix one with probability p = 0.25 when t &le; 0.6 (t = 0 is pure noise). See the paper for details.

## Citation

```bibtex
@article{degeorge2026farimagenettexttoimagegeneration,
    title   = {How far can we go with ImageNet for Text-to-Image generation?},
    author  = {Lucas Degeorge and Arijit Ghosh and Nicolas Dufour and David Picard and Vicky Kalogeiton},
    journal = {Transactions on Machine Learning Research},
    year    = {2026},
}
```
