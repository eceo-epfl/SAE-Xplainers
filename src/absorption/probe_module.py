from math import exp, log
from typing import Any, Callable, Dict, Optional, Tuple

import torch
from pytorch_lightning import LightningModule
from torch import nn, optim


def _calc_pos_weights(y: torch.Tensor) -> torch.Tensor:
    num_pos_samples = y.sum(dim=0)
    num_neg_samples = len(y) - num_pos_samples
    return num_neg_samples / num_pos_samples


def _get_exponential_decay_scheduler(
    optimizer: optim.Optimizer,  # type: ignore
    start_lr: float,
    end_lr: float,
    num_steps: int,
) -> optim.lr_scheduler.ExponentialLR:
    gamma = exp(log(end_lr / start_lr) / num_steps)
    return optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)


class LinearProbe(nn.Module):
    """
    Based on by https://github.com/jbloomAus/alphabetical_probe/blob/main/src/probes.py
    """

    def __init__(self, input_dim: int, num_outputs: int = 1):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_outputs)

    def forward(self, x) -> torch.Tensor:
        return self.fc(x)

    @property
    def weights(self) -> torch.Tensor:
        return self.fc.weight

    @property
    def biases(self) -> torch.Tensor:
        return self.fc.bias


class KSparseProbe(nn.Module):
    weight: torch.Tensor  # shape (k)
    bias: torch.Tensor  # scalar
    feature_ids: torch.Tensor  # shape (k)

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, feature_ids: torch.Tensor):
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.feature_ids = feature_ids

    @property
    def k(self) -> int:
        return self.weight.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        filtered_acts = x[:, self.feature_ids] if len(x.shape) == 2 else x[self.feature_ids]
        return filtered_acts @ self.weight + self.bias


class ProbeModule(LightningModule):
    def __init__(
        self,
        input_dim: int,
        num_concepts: int,
        pos_weights: torch.Tensor,
        lr: float,
        end_lr: float,
        weight_decay: float,
        optimizer_name: str = "adam",
        extra_loss_fn: Optional[Callable[[LinearProbe, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.probe = LinearProbe(input_dim, num_concepts)
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weights).to(self.device)
        self.extra_loss_fn = extra_loss_fn

    def step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        x, y = batch  # y here should be one hot
        logits = self.probe(x)
        loss = self.loss_fn(logits, y)
        preds = torch.sigmoid(logits)
        preds = (preds > 0.5).float()
        acc = (preds == y).float().mean()
        if self.extra_loss_fn is not None:
            loss += self.extra_loss_fn(self.probe, x, y)
        return loss, acc

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss, acc = self.step(batch)
        self.log("train/loss", loss, on_epoch=True, prog_bar=True)
        self.log("train/acc", acc, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss, acc = self.step(batch)
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        self.log("val/acc", acc, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self) -> Dict[str, Any]:
        if self.hparams.optimizer_name == "Adam":
            optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        elif self.hparams.optimizer_name == "SGD":
            optimizer = torch.optim.SGD(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        elif self.hparams.optimizer_name == "AdamW":
            optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {self.hparams.optimizer_name}")

        scheduler = _get_exponential_decay_scheduler(
            optimizer,
            start_lr=self.hparams.lr,
            end_lr=self.hparams.end_lr,
            num_steps=self.trainer.max_epochs,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
