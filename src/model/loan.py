import json
from typing import Tuple

import torch
import torch.nn as nn


class LOAN(nn.Module):
    """Location-aware Adaptive Normalization layer"""

    def __init__(self, in_channels: int, cond_channels: int, norm: bool = True, json_path: str = None):
        super(LOAN, self).__init__()

        self.in_channels = in_channels
        self.cond_channels = cond_channels
        self.norm = norm
        self.k_channels = 2 * cond_channels

        self.mlp = nn.Sequential(
            nn.Linear(self.cond_channels, self.k_channels),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(self.k_channels, affine=False),
        )

        # projection layers
        self.mlp_gamma = nn.Linear(self.k_channels, self.in_channels)
        self.mlp_beta = nn.Linear(self.k_channels, self.in_channels)

        self.mlp_beta.apply(self.init_weights)
        self.mlp_gamma.apply(self.init_weights)

        if json_path is not None:
            with open(json_path, "r") as f:
                json_data = json.load(f)

        pos_mean = torch.tensor([json_data["lat_mean"], json_data["lon_mean"]], dtype=torch.float32)
        pos_std = torch.tensor([json_data["lat_std"], json_data["lon_std"]], dtype=torch.float32)
        self.register_buffer("pos_mean", pos_mean)
        self.register_buffer("pos_std", pos_std)

    def init_weights(self, m: nn.Parameter):
        # classname = m.__class__.__name__
        if isinstance(m, torch.nn.Conv2d):
            torch.nn.init.normal_(m.weight.data, 0.0, 0.01)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias.data, 0.0)

        elif isinstance(m, torch.nn.Linear):
            torch.nn.init.normal_(m.weight.data, 0.0, 0.01)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias.data, 0.0)

    def generate_one_hot(self, labels: torch.Tensor) -> torch.Tensor:

        con_map = torch.nn.functional.one_hot(labels, num_classes=10)
        con_map = torch.permute(con_map, (0, 3, 2, 1))
        return con_map.float()

    def forward(
        self, x: torch.Tensor, lat: torch.Tensor, long: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        input tensor x [B, C]
        lat [B, 1]
        long [B, 1]
        """

        # BatchNorm with access to the stats of the current batch
        if self.norm:
            mean = x.mean(dim=0, keepdim=True)
            var = x.var(dim=0, unbiased=False, keepdim=True)
            std = torch.sqrt(var)
            normalized = (x - mean) / (std + 1e-5)
            self._cached_mean = mean
            self._cached_std = std
        else:
            normalized = x
            self._cached_mean = None
            self._cached_std = None

        con_map = torch.cat((lat, long), dim=1)
        con_map = (con_map - self.pos_mean) / self.pos_std

        actv = self.mlp(con_map)
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)

        # apply scale and bias after duplication along the D time dimension
        out = normalized * (1 + gamma) + beta

        return out, 1 + gamma, beta
