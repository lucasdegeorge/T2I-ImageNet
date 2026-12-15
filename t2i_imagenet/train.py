"""Train SiT-I with Hydra: python t2i_imagenet/train.py experiment=sit_L_256_cutmix [overrides]"""

import hydra
import lightning.pytorch as L
import torch
from hydra.utils import instantiate

torch.set_float32_matmul_precision("high")


@hydra.main(version_base=None, config_path="configs", config_name="config")
def train(cfg):
    L.seed_everything(cfg.seed, workers=True)
    datamodule = instantiate(cfg.data)
    model = instantiate(cfg.model)
    trainer = instantiate(cfg.trainer)
    trainer.fit(model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)


if __name__ == "__main__":
    train()
