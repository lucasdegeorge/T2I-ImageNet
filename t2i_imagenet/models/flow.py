"""Lightning module for flow-matching training of SiT-I."""

import lightning.pytorch as L
import torch
from ema_pytorch import EMA

from t2i_imagenet.models.processing import TrainPreprocessing, add_noise


class WarmupConstantLR:
    """Linear warmup (per optimizer step) then constant learning rate."""

    def __init__(self, optimizer, warmup_steps: int, start_warmup_lr: float = 0.0):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.start_warmup_lr = start_warmup_lr
        self.base_lr = None

    def step(self, step):
        if self.base_lr is None:
            self.base_lr = [group["lr"] for group in self.optimizer.param_groups]
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lr):
            if step < self.warmup_steps:
                alpha = step / max(self.warmup_steps, 1)
                group["lr"] = self.start_warmup_lr + (base_lr - self.start_warmup_lr) * alpha
            else:
                group["lr"] = base_lr

    def state_dict(self):
        return {k: v for k, v in self.__dict__.items() if k != "optimizer"}

    def load_state_dict(self, state_dict):
        self.__dict__.update(state_dict)


class FlowMatching(L.LightningModule):
    """Trains ``network`` to predict the velocity ``x_clean - noise`` with an MSE loss.

    :param network: the denoiser (``DiTTextCond``).
    :param optimizer: partial ``torch.optim`` constructor.
    :param lr_scheduler: partial ``WarmupConstantLR``.
    :param train_preprocessing: ``TrainPreprocessing`` (timesteps, latent normalization, CutMix).
    :param ema_beta / ema_update_after_step / ema_update_every: EMA of the weights (used for sampling).
    :param use_compile: ``torch.compile`` the network.
    """

    def __init__(
        self,
        network,
        optimizer,
        lr_scheduler,
        train_preprocessing=None,
        ema_beta: float = 0.9999,
        ema_update_after_step: int = 10000,
        ema_update_every: int = 10,
        use_compile: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["network", "train_preprocessing"])
        self.network = torch.compile(network) if use_compile else network
        self.ema_network = EMA(
            self.network,
            beta=ema_beta,
            update_after_step=ema_update_after_step,
            update_every=ema_update_every,
            include_online_model=False,
        )
        self.ema_network.requires_grad_(False)
        self.ema_network.eval()
        self.train_preprocessing = train_preprocessing or TrainPreprocessing()
        self.optim = optimizer
        self.lr_scheduler = lr_scheduler
        self.strict_loading = False

    def training_step(self, batch, batch_idx):
        batch = self.train_preprocessing(batch)
        batch["noisy_imgs"], batch["true_velocity"] = add_noise(batch["clean_imgs"], batch["timesteps"])
        batch = self.network(batch)
        loss = ((batch["out"] - batch["true_velocity"]) ** 2).mean()
        self.log("loss/train", loss, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.ema_network.update()

    def configure_optimizers(self):
        network = getattr(self.network, "_orig_mod", self.network)
        decay, no_decay = [], []
        for name, param in network.named_parameters():
            if param.requires_grad:
                (no_decay if param.ndim == 1 or name.endswith(".bias") else decay).append(param)
        optimizer = self.optim(
            [
                {"params": decay, "weight_decay": self.optim.keywords.get("weight_decay", 0.0)},
                {"params": no_decay, "weight_decay": 0.0},
            ]
        )
        return [optimizer], [{"scheduler": self.lr_scheduler(optimizer), "interval": "step"}]

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(self.global_step)
