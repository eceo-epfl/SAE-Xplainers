# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

# credits: https://github.com/ashleve/lightning-hydra-template/blob/main/src/models/mnist_module.py
from typing import Any, Dict, List, Tuple, Union

from einops import rearrange
import torch
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torchmetrics import AveragePrecision, F1Score
from torchvision.transforms import transforms

from climax.utils.lr_scheduler import LinearWarmupCosineAnnealingLR
import segmentation_models_pytorch as smp

from src.proto.ppnet import PPNet
from src.proto.proto_utils import KLDLoss, joint, last_only, list_of_distances, warm_only


class ProtoFireForecastModule(LightningModule):
    """Lightning module for fire forecasting with the ClimaX model.
    """

    def __init__(
        self,
        proto: PPNet,
        training_phase: int,
        hrs_each_step: int = 192,
        sea_masked: bool = False,
        loss: str = "dice",
        mult_decay: bool = False,
        optimizer_type: str = "adamw",
        scheduler_type: str = "linear_warmup_cosine_annealing",
        lr: float = 0.001,
        lr_adjusted_factor: float = 1.,
        beta_1: float = 0.9,
        beta_2: float = 0.99,
        weight_decay: float = 1e-5,
        warmup_epochs: int = 10000,
        max_epochs: int = 200000,
        warmup_start_lr: float = 1e-8,
        eta_min: float = 1e-8,
        loss_weight_kld: float = 1.0,
        loss_weight_l1: float = 1.0,
        lr_decay_factor: float = 0.1,
        lr_patience: int = 5,
        polynomial_power: float = 1.0,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["proto"])
        self.proto = proto

        print(f"Loss function: {loss}")
        if loss == "dice":
            self.criterion = smp.losses.DiceLoss(mode="multiclass")
        elif loss == "ce":
            self.criterion = torch.nn.CrossEntropyLoss()

        self.reg_criterion = KLDLoss(prototype_class_identity=self.proto.prototype_class_identity)

        self.val_auprc = AveragePrecision(
                pos_label=1, num_classes=1)
        self.val_f1 = F1Score(task="binary", threshold=0.5)
        self.test_auprc = AveragePrecision(
                pos_label=1, num_classes=1)
        self.test_f1 = F1Score(task="binary", threshold=0.5)
        self.tune_bottleneck = False

        self.training_phase = training_phase
        if self.training_phase == 0:
            warm_only(model=self.proto)
        elif self.training_phase == 1:
            joint(model=self.proto)
        else:
            last_only(model=self.proto)

    def set_denormalization(self, mean: float, std: float):
        self.denormalization = transforms.Normalize(mean, std)

    def set_lat_lon(self, lat, lon):
        raise NotImplementedError("Latitude is not constant in FireForecastModule")

    def set_target_shift(self, target_shift: int): # Could replace above set_pred_range
        self.target_shift = target_shift # In Days not hours here

    def set_val_clim(self, clim):
        raise NotImplementedError("No Climatology in FireForecastModule")

    def set_test_clim(self, clim):
        raise NotImplementedError("No Climatology in FireForecastModule")

    def step(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Tuple[torch.Tensor]]:

        x_local = batch["x_local"]
        x_local_mask = batch["x_local_mask"]
        y_local = batch["y_local"]


        if self.global_step == 0:
            # print the shapes of the inputs and outputs
            print(f'x_local shape: {x_local.shape}')
            print(f'y_local shape: {y_local.shape}')

        variables = self.proto.features.default_vars
        predict_ranges = torch.ones(x_local.shape[0]).to(torch.long) * self.target_shift
        lead_times = self.hparams.hrs_each_step * predict_ranges / 100
        lead_times = lead_times.to(x_local.dtype)
        lead_times = lead_times.to(x_local.device)

        # Align Loss Processing with SeasFire Modules
        logits, proto_distances = self.proto.forward(x_local, lead_times, variables)
        # logits shape: (batch_size, num_classes, height, width)

        if self.global_step == 0:
            print('logits shape: ', logits.shape)
        if self.hparams.sea_masked:
            raise NotImplementedError("Sea Masked not implemented in FireForecastModule")

        # Same Fix as init_weight in PPNet
        per_class_weights = 1 - torch.t(self.proto.prototype_class_identity.to(self.device))
        l1_mask = per_class_weights.unsqueeze(1)
        l1_mask = l1_mask.expand(-1, self.proto.features.patch_size ** 2, -1)
        l1_mask = l1_mask.reshape(self.proto.num_classes * self.proto.features.patch_size ** 2, -1)
        l1 = (self.proto.last_layer.weight * l1_mask).norm(p=1)

        y_local_down = F.interpolate(
            y_local.unsqueeze(1).float(),  # (32, 80, 80) -> (32, 1, 80, 80)
            size=(80 // self.proto.features.patch_size, 80 // self.proto.features.patch_size),  # (20, 20)
            mode="nearest"
        ).squeeze(1).int()  # -> (32, 20, 20)
        kld = self.reg_criterion(proto_distances, y_local_down)
        main_loss = self.criterion(logits, y_local)
        loss = (main_loss
                + self.hparams.loss_weight_kld * kld
                + self.hparams.loss_weight_l1 * l1)

        preds = torch.nn.functional.softmax(logits, dim=1)[:, 1]
        preds[x_local_mask] = 0 # TODO: Should we mask ?
        if self.global_step == 0:
            print('preds shape: ', preds.shape)

        return loss, preds, y_local, x_local, (main_loss, kld, l1)

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, torch.Tensor]:
        loss, _, _, _, losses = self.step(batch)
        self.log("train/loss", loss, on_step=False,
                 on_epoch=True, prog_bar=True)

        # Logging the losses separately for better analysis
        main_loss, kld, l1 = losses
        self.log("train/main_loss", main_loss, on_step=False, on_epoch=True)
        self.log("train/kld_loss", kld, on_step=False, on_epoch=True)
        self.log("train/l1_loss", l1, on_step=False, on_epoch=True)

        return {"loss": loss}

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, torch.Tensor]:
        loss, preds, targets, inputs, losses = self.step(batch)
        self.val_auprc.update(preds, targets)
        self.val_f1.update(preds, targets)
        self.log("val/auprc", self.val_auprc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/f1", self.val_f1, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        # Logging the losses separately for better analysis
        main_loss, kld, l1 = losses
        self.log("val/main_loss", main_loss, on_step=False, on_epoch=True)
        self.log("val/kld_loss", kld, on_step=False, on_epoch=True)
        self.log("val/l1_loss", l1, on_step=False, on_epoch=True)
        return {"loss": loss, "preds": preds.detach().cpu(), "targets": targets.detach().cpu(),
                "inputs": inputs.detach().cpu()}

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, torch.Tensor]:
        loss, preds, targets, _, losses = self.step(batch)
        self.test_auprc.update(preds, targets)
        self.test_f1.update(preds, targets)
        self.log("test/auprc", self.test_auprc, on_step=False, on_epoch=True, prog_bar=False)
        self.log("test/f1", self.test_f1, on_step=False, on_epoch=True, prog_bar=False)
        self.log("test/loss", loss, on_step=False, on_epoch=True)

        # Logging the losses separately for better analysis
        main_loss, kld, l1 = losses
        self.log("test/main_loss", main_loss, on_step=False, on_epoch=True)
        self.log("test/kld_loss", kld, on_step=False, on_epoch=True)
        self.log("test/l1_loss", l1, on_step=False, on_epoch=True)
        return {"loss": loss, "preds": preds.detach().cpu(), "targets": targets.detach().cpu()}

    def predict_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:

        x_local = batch["x_local"]
        x_local_mask = batch["x_local_mask"]

        variables = self.proto.features.default_vars
        predict_ranges = torch.ones(x_local.shape[0]).to(torch.long) * self.target_shift
        lead_times = self.hparams.hrs_each_step * predict_ranges / 100
        lead_times = lead_times.to(x_local.dtype)
        lead_times = lead_times.to(x_local.device)

        # Align Loss Processing with SeasFire Modules
        _, proto_activations = self.proto.forward(x_local, lead_times, variables, return_activations=True)
        proto_activations = rearrange(proto_activations, 'n p h w -> n p (h w)') # Align with SAE dataloader
        return proto_activations


    def on_validation_epoch_end(self):
        p = self.proto.prototype_vectors.view(self.proto.prototype_vectors.shape[0], -1).cpu()
        with torch.no_grad():
            p_avg_pair_dist = torch.mean(list_of_distances(p, p))
        self.log("val/avg_dist_proto", p_avg_pair_dist.item())


    def _optimizer_factory(self, name: str = "adamw") -> torch.optim.Optimizer:
        if name == "adamw":
            return torch.optim.AdamW # ClimaX uses AdamW by default
        elif name == "adam":
            return torch.optim.Adam # SeasFire uses Adam by default
        else:
            raise ValueError(f"Unsupported optimizer: {name}")

    def _scheduler_factory(self, name: str = "linear_warmup_cosine_annealing") -> torch.optim.lr_scheduler.LRScheduler:
        if name == "linear_warmup_cosine_annealing":
            return LinearWarmupCosineAnnealingLR # ClimaX uses LinearWarmupCosineAnnealingLR by default
        elif name == "reduce_on_plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau # SeasFire uses ReduceLROnPlateau by default
        elif name == "polynomial":
            return torch.optim.lr_scheduler.PolynomialLR
        else:
            return None

    def configure_optimizers(self) -> Dict[str, Any]:

        if self.training_phase == 0:  # warmup
            optimizer_specs = [
                {
                    "params": list(self.proto.add_on_layers.parameters()) + [self.proto.prototype_vectors],
                    "lr": self.hparams.lr,
                    "betas": (self.hparams.beta_1, self.hparams.beta_2),
                    "weight_decay": self.hparams.weight_decay,
                },
            ]

        elif self.training_phase == 1:  # joint

            no_decay = []
            adjusted_lr = []

            for name, m in self.proto.features.named_parameters():

                if self.hparams.mult_decay and any([params_name in name for params_name in ["var_embed", "pos_embed",  "time_pos_embed"]]):
                    no_decay.append(m)

                else:
                    adjusted_lr.append(m)

            optimizer_specs = [
                {
                    "params": list(self.proto.add_on_layers.parameters()) + [self.proto.prototype_vectors],
                    "lr": self.hparams.lr,
                    "betas": (self.hparams.beta_1, self.hparams.beta_2),
                    "weight_decay": self.hparams.weight_decay,
                },
                {
                    "params": adjusted_lr,
                    "lr": self.hparams.lr * self.hparams.lr_adjusted_factor,
                    "betas": (self.hparams.beta_1, self.hparams.beta_2),
                    "weight_decay": self.hparams.weight_decay,
                },
                {
                    "params": no_decay,
                    "lr": self.hparams.lr,
                    "betas": (self.hparams.beta_1, self.hparams.beta_2),
                    "weight_decay": 0,
                },
            ]
        else:  # last_only
            optimizer_specs = [
                {
                    "params": self.proto.last_layer.parameters(),
                    "lr": self.hparams.lr,
                    "betas": (self.hparams.beta_1, self.hparams.beta_2),
                    "weight_decay": self.hparams.weight_decay,
                },
            ]

        optimizer_func = self._optimizer_factory(name=self.hparams.optimizer_type)
        optimizer = optimizer_func(
            optimizer_specs
        )

        scheduler_func = self._scheduler_factory(name=self.hparams.scheduler_type)

        if scheduler_func is None:
            return {"optimizer": optimizer}

        ### Setup scheduler kwargs based on type
        scheduler_kwargs = {
            "linear_warmup_cosine_annealing": dict(
                warmup_epochs=self.hparams.warmup_epochs,
                max_epochs=self.hparams.max_epochs,
                warmup_start_lr=self.hparams.warmup_start_lr,
                eta_min=self.hparams.eta_min,
            ),
            "reduce_on_plateau": dict(
                mode="min",
                factor=self.hparams.lr_decay_factor,
                patience=self.hparams.lr_patience,
            ),
            "polynomial": dict(
                total_iters=self.hparams.max_epochs,
                power=self.hparams.polynomial_power,
            ),
        }[self.hparams.scheduler_type]
        lr_scheduler = scheduler_func(
            optimizer,
            **scheduler_kwargs
        )
        scheduler = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1, "monitor": "train/loss"}

        return {"optimizer": optimizer, "lr_scheduler": scheduler}
