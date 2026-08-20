# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

# credits: https://github.com/ashleve/lightning-hydra-template/blob/main/src/models/mnist_module.py
from typing import Any, Dict, List, Tuple, Union

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from climax.utils.lr_scheduler import LinearWarmupCosineAnnealingLR
from climax.utils.pos_embed import interpolate_pos_embed
from einops import rearrange
from omegaconf import ListConfig
from pytorch_lightning import LightningModule
from torchmetrics import AveragePrecision, F1Score
from torchvision.transforms import transforms

from src.downstream.arch import ClimaX
from src.downstream.bottleneck_model import BottleneckModel
from src.downstream.vit_arch import ViTWrapper


class FireForecastModule(LightningModule):
    """Lightning module for fire forecasting with the ClimaX model."""

    def __init__(
        self,
        net: Union[ClimaX, ViTWrapper],
        pretrained_path: str = "",
        pretrained_vars: List[str] = None,
        match_vars: Dict[str, str] = None,
        init_method: str = None,
        hrs_each_step: int = 192,
        sea_masked: bool = False,
        loss: str = "dice",
        mult_decay: bool = False,
        optimizer_type: str = "adamw",
        scheduler_type: str = "linear_warmup_cosine_annealing",
        lr: float = 0.001,
        lr_type: str = None,
        lr_adjusted_factor: float = 1.0,
        beta_1: float = 0.9,
        beta_2: float = 0.99,
        weight_decay: float = 1e-5,
        warmup_epochs: int = 10000,
        max_epochs: int = 200000,
        warmup_start_lr: float = 1e-8,
        eta_min: float = 1e-8,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net"])
        self.net = net
        if pretrained_path is not None and pretrained_path != "" and isinstance(self.net, ClimaX):
            self.load_pretrained_weights(pretrained_path, match_vars, pretrained_vars, init_method)

        print(f"Loss function: {loss}")
        if loss == "dice":
            self.criterion = smp.losses.DiceLoss(mode="multiclass")
        elif loss == "ce":
            self.criterion = torch.nn.CrossEntropyLoss()

        self.val_auprc = AveragePrecision(pos_label=1, num_classes=1)
        self.val_f1 = F1Score(task="binary", threshold=0.5)
        self.test_auprc = AveragePrecision(pos_label=1, num_classes=1)
        self.test_f1 = F1Score(task="binary", threshold=0.5)
        self.tune_bottleneck = False

    @torch.no_grad()
    def load_pretrained_weights(
        self,
        pretrained_path: str,
        match_vars: Dict[str, List[str]] = None,
        pretrained_vars: List[str] = None,
        init_method: str = None,
    ):
        if pretrained_path.startswith("http"):
            checkpoint = torch.hub.load_state_dict_from_url(pretrained_path)
        else:
            checkpoint = torch.load(pretrained_path, map_location=torch.device("cpu"))
        print("Loading pre-trained checkpoint from: %s" % pretrained_path)
        checkpoint_model = checkpoint["state_dict"]
        # interpolate positional embedding
        interpolate_pos_embed(self.net, checkpoint_model, new_size=self.net.img_size)

        state_dict = self.state_dict()
        if self.net.parallel_patch_embed:
            if "token_embeds.proj_weights" not in checkpoint_model.keys():
                raise ValueError(
                    "Pretrained checkpoint does not have token_embeds.proj_weights for parallel processing. Please convert the checkpoints first or disable parallel patch_embed tokenization."
                )

        # checkpoint_keys = list(checkpoint_model.keys())
        for k in list(checkpoint_model.keys()):
            if "channel" in k:
                checkpoint_model[k.replace("channel", "var")] = checkpoint_model[k]
                del checkpoint_model[k]

            if "head" in k:  # initialize head from scratch
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]
                continue

        if pretrained_vars is not None:
            for key in self.net.default_vars:
                if key in match_vars:
                    key_id = self.net.get_var_ids((key,), device="cpu")
                    values = match_vars[key]
                    if not isinstance(values, list) and not isinstance(values, ListConfig):
                        values = [values]  # Ensure values is a list

                    weight_sum = None
                    bias_sum = None
                    var_embed = None
                    count = 0

                    for value in values:
                        var_id = pretrained_vars.index(value)
                        token_embeds_weights = {
                            "proj.weight": checkpoint_model.get(f"net.token_embeds.{var_id}.proj.weight"),
                            "proj.bias": checkpoint_model.get(f"net.token_embeds.{var_id}.proj.bias"),
                        }

                        # Accumulate weights and biases
                        if weight_sum is None:
                            weight_sum = token_embeds_weights["proj.weight"].clone()
                            bias_sum = token_embeds_weights["proj.bias"].clone()
                            var_embed = checkpoint_model.get(f"net.var_embed")[0, var_id, :].clone()
                        else:
                            weight_sum += token_embeds_weights["proj.weight"]
                            bias_sum += token_embeds_weights["proj.bias"]
                            var_embed += checkpoint_model.get(f"net.var_embed")[0, var_id, :]
                        count += 1

                    # Compute the average weights and biases
                    avg_weights = weight_sum / count
                    avg_bias = bias_sum / count

                    # Load averaged weights into the model
                    self.net.token_embeds[key_id].load_state_dict(
                        {
                            "proj.weight": avg_weights,
                            "proj.bias": avg_bias,
                        }
                    )
                    self.net.var_embed[0, key_id, :] = var_embed / count
                    print(f"Initializing from pretrained checkpoint the variable {key} with Id {key_id.item()}")

                elif init_method is not None:
                    key_id = self.net.get_var_ids((key,), device="cpu").item()

                    if init_method == "zero":
                        token_embeds_weights = {
                            "proj.weight": torch.zeros_like(state_dict[f"net.token_embeds.{key_id}.proj.weight"]),
                            "proj.bias": torch.zeros_like(state_dict[f"net.token_embeds.{key_id}.proj.bias"]),
                        }
                        self.net.var_embed[0, key_id, :] = torch.zeros_like(state_dict[f"net.var_embed"][0, key_id, :])
                    elif init_method == "mean":
                        all_weights = []
                        all_biases = []
                        for var_id in range(len(pretrained_vars)):
                            all_weights.append(checkpoint_model[f"net.token_embeds.{var_id}.proj.weight"])
                            all_biases.append(checkpoint_model[f"net.token_embeds.{var_id}.proj.bias"])

                        global_mean_weight = torch.stack(all_weights).mean(dim=0)
                        global_mean_bias = torch.stack(all_biases).mean(dim=0)

                        token_embeds_weights = {
                            "proj.weight": global_mean_weight,
                            "proj.bias": global_mean_bias,
                        }
                        self.net.var_embed[0, key_id, :] = checkpoint_model[f"net.var_embed"].mean(
                            dim=1
                        )  # dimension 1 is the variable dimension
                    else:
                        raise ValueError(f"Unsupported initialization method: {init_method}")

                    # Load initialized weights into the model
                    self.net.token_embeds[key_id].load_state_dict(token_embeds_weights)
                    print(f"Initialized weights for variable {key} outside match_vars with method '{init_method}'.")

        print(f"Removing Var embedding from pretrained checkpoint")
        del checkpoint_model["net.var_embed"]

        for k in list(checkpoint_model.keys()):
            if "token_embeds" in k:  # initialize rest tokens from scratch
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]
                continue

        for k in list(checkpoint_model.keys()):
            if k not in state_dict.keys() or checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        # load pre-trained model
        msg = self.load_state_dict(checkpoint_model, strict=False)
        print(msg)

    def set_denormalization(self, mean: float, std: float):
        self.denormalization = transforms.Normalize(mean, std)

    def set_lat_lon(self, lat, lon):
        raise NotImplementedError("Latitude is not constant in FireForecastModule")

    def set_target_shift(self, target_shift: int):  # Could replace above set_pred_range
        self.target_shift = target_shift  # In Days not hours here

    def set_val_clim(self, clim):
        raise NotImplementedError("No Climatology in FireForecastModule")

    def set_test_clim(self, clim):
        raise NotImplementedError("No Climatology in FireForecastModule")

    def set_bottleneck(self, sae: nn.Module):
        bottleneck_model = BottleneckModel(base_model=self.net, sae_bottleneck=sae)
        self.net = bottleneck_model
        self.tune_bottleneck = True

    def step(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor]:

        x_local = batch["x_local"]
        x_local_mask = batch["x_local_mask"]
        y_local = batch["y_local"]

        if self.global_step == 0:
            # print the shapes of the inputs and outputs
            print(f"x_local shape: {x_local.shape}")
            print(f"y_local shape: {y_local.shape}")

        variables = self.net.default_vars
        predict_ranges = torch.ones(x_local.shape[0]).to(torch.long) * self.target_shift
        lead_times = self.hparams.hrs_each_step * predict_ranges / 100
        lead_times = lead_times.to(x_local.dtype)
        lead_times = lead_times.to(x_local.device)

        # Align Loss Processing with SeasFire Modules
        _, logits = self.net.forward(x_local, y_local, lead_times, variables, out_variables=None, metric=None, lat=None)
        # logits shape: (batch_size, num_classes, height, width)

        if self.global_step == 0:
            print("logits shape: ", logits.shape)
        if self.hparams.sea_masked:
            raise NotImplementedError("Sea Masked not implemented in FireForecastModule")

        loss = self.criterion(logits, y_local)
        preds = torch.nn.functional.softmax(logits, dim=1)[:, 1]
        preds[x_local_mask] = 0  # TODO: Should we mask ?
        if self.global_step == 0:
            print("preds shape: ", preds.shape)

        return loss, preds, y_local, x_local

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, torch.Tensor]:
        loss, _, _, _ = self.step(batch)
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        return {"loss": loss}

    def validation_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, torch.Tensor]:
        loss, preds, targets, inputs = self.step(batch)
        self.val_auprc.update(preds, targets)
        self.val_f1.update(preds, targets)
        self.log("val/auprc", self.val_auprc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/f1", self.val_f1, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return {
            "loss": loss,
            "preds": preds.detach().cpu(),
            "targets": targets.detach().cpu(),
            "inputs": inputs.detach().cpu(),
        }

    def test_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, torch.Tensor]:
        loss, preds, targets, _ = self.step(batch)
        self.test_auprc.update(preds, targets)
        self.test_f1.update(preds, targets)
        self.log("test/auprc", self.test_auprc, on_step=False, on_epoch=True, prog_bar=False)
        self.log("test/f1", self.test_f1, on_step=False, on_epoch=True, prog_bar=False)
        self.log("test/loss", loss, on_step=False, on_epoch=True)
        return {"loss": loss, "preds": preds.detach().cpu(), "targets": targets.detach().cpu()}

    def predict_step(self, batch: Dict[str, Any], batch_idx: int) -> torch.Tensor:

        x_local = batch["x_local"]
        x_local_mask = batch["x_local_mask"]

        variables = self.net.default_vars
        predict_ranges = torch.ones(x_local.shape[0]).to(torch.long) * self.target_shift
        lead_times = self.hparams.hrs_each_step * predict_ranges / 100
        lead_times = lead_times.to(x_local.dtype)
        lead_times = lead_times.to(x_local.device)

        out_transformers = self.net.forward_encoder(x_local, lead_times, variables)  # B, L, D
        # out_transformers[x_local_mask] = 0
        out_transformers = rearrange(out_transformers, "n l d -> n d l")  # Align with SAE dataloader
        return out_transformers

    def _optimizer_factory(self, name: str = "adamw") -> torch.optim.Optimizer:
        if name == "adamw":
            return torch.optim.AdamW  # ClimaX uses AdamW by default
        elif name == "adam":
            return torch.optim.Adam  # SeasFire uses Adam by default
        else:
            raise ValueError(f"Unsupported optimizer: {name}")

    def _scheduler_factory(self, name: str = "linear_warmup_cosine_annealing") -> torch.optim.lr_scheduler.LRScheduler:
        if name == "linear_warmup_cosine_annealing":
            return LinearWarmupCosineAnnealingLR  # ClimaX uses LinearWarmupCosineAnnealingLR by default
        elif name == "reduce_on_plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau  # SeasFire uses ReduceLROnPlateau by default
        else:
            raise ValueError(f"Unsupported scheduler: {name}")

    def configure_optimizers(self) -> Dict[str, Any]:

        other_params = []
        no_decay = []
        adjusted_lr = []

        for name, m in self.named_parameters():

            if self.tune_bottleneck:
                if "head" not in name:
                    m.requires_grad = False
                    continue

            if self.hparams.mult_decay and any(
                [params_name in name for params_name in ["var_embed", "pos_embed", "time_pos_embed"]]
            ):
                no_decay.append(m)

            elif self.hparams.lr_type is not None and not any(
                [
                    params_name in name
                    for params_name in [
                        "token_embeds",
                        "var_embed",
                        "var_agg",
                        "var_query",
                        "pos_embed",
                        "time_pos_embed",
                        "head",
                    ]
                ]
            ):
                if self.hparams.lr_type == "adjusted":
                    adjusted_lr.append(m)
                elif self.hparams.lr_type == "freeze":
                    m.requires_grad = False
            else:
                other_params.append(m)

        frozen_param_names = [name for name, m in self.named_parameters() if not m.requires_grad]
        print(f"Frozen parameters: {frozen_param_names}")

        optimizer_func = self._optimizer_factory(name=self.hparams.optimizer_type)
        optimizer = optimizer_func(
            [
                {
                    "params": other_params,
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
        )

        scheduler_func = self._scheduler_factory(name=self.hparams.scheduler_type)
        lr_scheduler = scheduler_func(
            optimizer,
            self.hparams.warmup_epochs,
            self.hparams.max_epochs,
            self.hparams.warmup_start_lr,
            self.hparams.eta_min,
        )
        scheduler = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1, "monitor": "train/loss"}

        return {"optimizer": optimizer, "lr_scheduler": scheduler}
