# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

# credits: https://github.com/ashleve/lightning-hydra-template/blob/main/src/models/mnist_module.py
from typing import Any, Dict, List, Tuple

from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule
from torchmetrics import JaccardIndex
from torchvision.transforms import transforms

from climax.utils.lr_scheduler import LinearWarmupCosineAnnealingLR
import segmentation_models_pytorch as smp

from src.downstream.vit_arch import ViTWrapper
from src.proto.ppnet import PPNet
from src.proto.proto_utils import KLDLoss, joint, last_only, warm_only

CLASS_NAMES = ["background", "TC", "AR"]


def jaccard_loss(logits: torch.Tensor, true: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Computes the Jaccard loss, a.k.a the IoU loss.
    Note that PyTorch optimizers minimize a loss. In this
    case, we would like to maximize the jaccard loss so we
    return the negated jaccard loss.
    Args:
        true: a tensor of shape [B, H, W] or [B, 1, H, W].
        logits: a tensor of shape [B, C, H, W]. Corresponds to
            the raw output or logits of the model.
        eps: added to the denominator for numerical stability.
    Returns:
        jacc_loss: the Jaccard loss.
    """
    num_classes = logits.shape[1]
    true_1_hot = F.one_hot(true, num_classes=num_classes)
    true_1_hot = true_1_hot.permute(0, 3, 1, 2).float()
    probas = F.softmax(logits, dim=1)
    true_1_hot = true_1_hot.type(logits.type())
    dims = (0,) + tuple(range(2, true.ndimension()))
    intersection = torch.sum(probas * true_1_hot, dims)
    cardinality = torch.sum(probas + true_1_hot, dims)
    union = cardinality - intersection
    jacc_loss = (intersection / (union + eps)).mean()
    return (1 - jacc_loss)

def ce_dice_loss(logits, true):
    ce_loss = torch.nn.CrossEntropyLoss()(logits, true)
    dice_loss = smp.losses.DiceLoss(mode="multiclass")(logits, true)
    return 0.5 * (ce_loss + dice_loss)


class ProtoClimateNetModule(LightningModule):
    """Lightning module for climatenet with the ClimaX+Prototype model.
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
        test_img_size: List[int] = [768, 1152],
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
        elif loss == "jaccard":
            self.criterion = jaccard_loss #smp.losses.JaccardLoss(mode="multiclass")
        elif loss == "ce-dice":
            self.criterion = ce_dice_loss

        self.reg_criterion = KLDLoss(prototype_class_identity=self.proto.prototype_class_identity)

        self.val_iou = JaccardIndex(num_classes=self.proto.num_classes, average="none")
        self.test_iou = JaccardIndex(num_classes=self.proto.num_classes, average="none")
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
        raise NotImplementedError("Latitude is not constant in ClimateNetModule")

    def set_target_shift(self, target_shift: int): # Could replace above set_pred_range
        self.target_shift = target_shift # In Days not hours here

    def set_val_clim(self, clim):
        raise NotImplementedError("No Climatology in ClimateNetModule")

    def set_test_clim(self, clim):
        raise NotImplementedError("No Climatology in ClimateNetModule")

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
            size=(self.proto.features.img_size[0] // self.proto.features.patch_size, self.proto.features.img_size[1] // self.proto.features.patch_size),  # (20, 20)
            mode="nearest"
        ).squeeze(1).int()  # -> (32, 20, 20)
        kld = self.reg_criterion(proto_distances, y_local_down)
        main_loss = self.criterion(logits, y_local)
        loss = (main_loss
                + self.hparams.loss_weight_kld * kld
                + self.hparams.loss_weight_l1 * l1)

        preds = logits.argmax(dim=1)
        preds[x_local_mask] = 0 # TODO: Should we mask ?
        if self.global_step == 0:
            print('preds shape: ', preds.shape)

        return loss, preds, y_local, x_local, (main_loss, kld, l1)

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, torch.Tensor]:
        loss, _, _, _, losses = self.step(batch)

        main_loss, kld, l1 = losses
        self.log("train/main_loss", main_loss, on_step=False, on_epoch=True)
        self.log("train/kld_loss", kld, on_step=False, on_epoch=True)
        self.log("train/l1_loss", l1, on_step=False, on_epoch=True)

        self.log("train/loss", loss, on_step=False,
                 on_epoch=True, prog_bar=True)

        return {"loss": loss}

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, torch.Tensor]:
        loss, preds, targets, inputs, losses = self.step(batch)
        self.val_iou.update(preds, targets)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        main_loss, kld, l1 = losses
        self.log("val/main_loss", main_loss, on_step=False, on_epoch=True)
        self.log("val/kld_loss", kld, on_step=False, on_epoch=True)
        self.log("val/l1_loss", l1, on_step=False, on_epoch=True)
        return {"loss": loss, "preds": preds.detach().cpu(), "targets": targets.detach().cpu(),
                "inputs": inputs.detach().cpu()}

    def on_validation_epoch_end(self):
        iou = self.val_iou.compute()
        for class_idx in range(len(iou)):
            self.log(f"val/iou_class_{CLASS_NAMES[class_idx]}", iou[class_idx], prog_bar=False)

        self.log("val/mean_iou", iou.mean(), prog_bar=True)
        self.val_iou.reset()

    def on_test_start(self):
        if self.hparams.test_img_size != (self.proto.features.img_size, self.proto.features.img_size):
            print(f"Interpolating positional embeddings to test image size {self.hparams.test_img_size}")
            self._interpolate_climax_pos_embed(self.proto.features, new_img_size=self.hparams.test_img_size)

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, torch.Tensor]:
        loss, preds, targets, _, losses = self.step(batch)
        self.test_iou.update(preds, targets)
        self.log("test/loss", loss, on_step=False, on_epoch=True)

        main_loss, kld, l1 = losses
        self.log("test/main_loss", main_loss, on_step=False, on_epoch=True)
        self.log("test/kld_loss", kld, on_step=False, on_epoch=True)
        self.log("test/l1_loss", l1, on_step=False, on_epoch=True)
        return {"loss": loss, "preds": preds.detach().cpu(), "targets": targets.detach().cpu()}

    def on_test_epoch_end(self):
        iou = self.test_iou.compute()
        for class_idx in range(len(iou)):
            self.log(f"test/iou_class_{CLASS_NAMES[class_idx]}", iou[class_idx], prog_bar=False)

        self.log("test/mean_iou", iou.mean(), prog_bar=True)
        self.test_iou.reset()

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


    @staticmethod
    @torch.no_grad()
    def _interpolate_climax_pos_embed(
        model: nn.Module,
        new_img_size: int,
    ):

        if isinstance(model, ViTWrapper):
            pos_embed = model.transformer.pos_embed
            class_token_pos_embed = pos_embed[:, :1]
            pos_embed = pos_embed[:, 1:]
        else:
            pos_embed = model.pos_embed  # [1, L, D]
            class_token_pos_embed = None
        patch_size = model.patch_size

        old_h = model.img_size[0] // patch_size
        old_w = model.img_size[1] // patch_size

        new_h = new_img_size[0] // patch_size
        new_w = new_img_size[1] // patch_size

        if old_h == new_h and old_w == new_w:
            # nothing to do
            return

        # [1, L, D] → [1, D, H, W]
        pos_embed = pos_embed.reshape(1, old_h, old_w, -1).permute(0, 3, 1, 2)

        # bicubic interpolation
        pos_embed = F.interpolate(
            pos_embed,
            size=(new_h, new_w),
            mode="bicubic",
            align_corners=False,
        )

        # back to [1, L, D]
        pos_embed = pos_embed.permute(0, 2, 3, 1).reshape(1, new_h * new_w, -1)

        if class_token_pos_embed is not None:
            pos_embed = torch.cat([class_token_pos_embed, pos_embed], dim=1)
            model.transformer.pos_embed = torch.nn.Parameter(pos_embed, requires_grad=True)
        else:
            model.pos_embed = torch.nn.Parameter(pos_embed, requires_grad=True)

        model.img_size = list(new_img_size)
        if isinstance(model, ViTWrapper):
            model.transformer.patch_embed.img_size = list(new_img_size)

        print(
            f"[PosEmbed] interpolated from "
            f"{(old_h, old_w)} → {(new_h, new_w)} patches"
        )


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
