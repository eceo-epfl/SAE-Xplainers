from typing import Callable, List, Tuple

import torch
import torch.nn as nn
from einops import rearrange


class BottleneckModel(nn.Module):
    def __init__(self, base_model: nn.Module, sae_bottleneck: nn.Module):
        super(BottleneckModel, self).__init__()
        self.base_model = base_model
        self.sae_bottleneck = sae_bottleneck
        self.head = nn.Linear(
            sae_bottleneck.dictionary.nb_concepts, self.base_model.num_classes * self.base_model.patch_size**2
        )

    @property
    def default_vars(self) -> List[str]:
        return self.base_model.default_vars

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        lead_times: torch.Tensor,
        variables: List[str],
        out_variables: List[str],
        metric: Callable,
        lat: torch.Tensor,
    ) -> Tuple[List[float], torch.Tensor]:  # Assuming these inputs are used in the base model (ClimaX)
        features = self.base_model.forward_encoder(x, lead_times, variables)
        features = rearrange(features, "b l d -> (b l) d")
        _, codes = self.sae_bottleneck.encode(features)

        preds = self.head(codes)  # B, L, C*p*p

        preds = rearrange(
            preds,
            "(b h w) (c p1 p2) -> b c (h p1) (w p2)",
            h=self.base_model.img_size[0] // self.base_model.patch_size,
            w=self.base_model.img_size[1] // self.base_model.patch_size,
            c=self.base_model.num_classes,
            p1=self.base_model.patch_size,
            p2=self.base_model.patch_size,
        )

        if metric is None:
            loss = None
        else:
            loss = [m(preds, y, out_variables, lat) for m in metric]

        return loss, preds

    def forward_encoder(self, x, lead_times, variables):
        return self.base_model.forward_encoder(x, lead_times, variables)
