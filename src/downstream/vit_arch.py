from itertools import chain
from typing import Callable, List, Tuple, Union

import timm
import torch
import torch.nn as nn
from einops import rearrange
from timm.models.vision_transformer import resize_pos_embed


class ViTWrapper(nn.Module):
    def __init__(
        self,
        default_vars: List[str],
        model_name: str,
        in_channels: int,
        img_size: Union[int, Tuple[int]] = 80,
        patch_size: int = 4,
        pretrained: bool = False,
        num_classes: int = 2,
        decoder_depth: int = 3,
        use_input_proj: bool = False,
        proj_out_chans: int = 3,
    ):
        super().__init__()

        self.default_vars = list(chain.from_iterable(default_vars))
        if isinstance(img_size, int):
            self.img_size = (img_size, img_size)
        else:
            self.img_size = img_size
        self.patch_size = patch_size

        self.use_input_proj = use_input_proj
        if use_input_proj:
            self.input_proj = nn.Conv2d(in_channels, proj_out_chans, kernel_size=1, bias=False)
            model_in_chans = proj_out_chans
        else:
            self.input_proj = None
            model_in_chans = in_channels

        self.transformer = timm.create_model(
            model_name,
            img_size=img_size,
            patch_size=patch_size,
            in_chans=model_in_chans,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
        )

        if pretrained:
            self._adjust_pretrained_weights(model_name, model_in_chans)

        # prediction head
        self.num_classes = num_classes
        self.head = nn.ModuleList()
        for _ in range(decoder_depth):
            self.head.append(nn.Linear(self.transformer.embed_dim, self.transformer.embed_dim))
            self.head.append(nn.GELU())
        self.head.append(nn.Linear(self.transformer.embed_dim, self.num_classes * patch_size**2))
        self.head = nn.Sequential(*self.head)

    def _adjust_pretrained_weights(self, model_name: str, model_in_chans: int):

        pretrained_model = timm.create_model(model_name, pretrained=True, num_classes=0, global_pool="")
        checkpoint = pretrained_model.state_dict()

        if hasattr(self.transformer, "pos_embed"):
            old_pos_embed = checkpoint["pos_embed"]
            new_pos_embed = resize_pos_embed(old_pos_embed, self.transformer.pos_embed)
            self.transformer.pos_embed.data.copy_(new_pos_embed)

        patch_proj_weight = checkpoint["patch_embed.proj.weight"]  # [embed_dim, 3, Kh, Kw]
        if patch_proj_weight.shape[2:] != (self.transformer.patch_embed.proj.kernel_size):
            # Interpolation
            kh, kw = self.transformer.patch_embed.proj.kernel_size
            patch_proj_weight = torch.nn.functional.interpolate(
                patch_proj_weight, size=(kh, kw), mode="bilinear", align_corners=False
            )
            self.transformer.patch_embed.proj.weight.data.copy_(patch_proj_weight)

    def forward_encoder(self, x: torch.Tensor, lead_times: torch.Tensor, variables: List[str]) -> torch.Tensor:
        if self.input_proj is not None:
            x = self.input_proj(x)
        x = self.transformer(x)
        if isinstance(self.transformer, timm.models.vision_transformer.VisionTransformer):
            x = x[:, 1:, :]  # remove cls token
        return x

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        lead_times: torch.Tensor,
        variables: List[str],
        out_variables: List[str],
        metric: Callable,
        lat: torch.Tensor,
    ) -> Tuple[List[float], torch.Tensor]:
        """Forward pass through the model."""
        out_transformers = self.forward_encoder(x, lead_times, variables)  # B, L, D
        preds = self.head(out_transformers)  # B, L, C*p*p

        preds = rearrange(
            preds,
            "b (h w) (c p1 p2) -> b c (h p1) (w p2)",
            h=self.img_size[0] // self.patch_size,
            w=self.img_size[1] // self.patch_size,
            c=self.num_classes,
            p1=self.patch_size,
            p2=self.patch_size,
        )

        if metric is None:
            loss = None
        else:
            loss = [(preds, y, out_variables, lat) for m in metric]

        return loss, preds

    def evaluate(self, x, y, lead_times, variables, out_variables, transform, metrics, lat, clim, log_postfix):
        _, preds = self.forward(x, y, lead_times, variables, out_variables, metric=None, lat=lat)
        return [m(preds, y, transform, out_variables, lat, clim, log_postfix) for m in metrics]
