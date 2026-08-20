from typing import Optional, Tuple

import torch
import torch.nn as nn
from overcomplete.sae.base import SAE


class GeoLinearEncoder(nn.Module):

    def __init__(
        self,
        input_shape: int,
        n_components: int,
        n_bands: int,
        output_activation: nn.Module = nn.ReLU,
        norm_layer: nn.Module = nn.Identity,
        device: str = "cpu",
    ):
        super().__init__()
        self.input_dim = input_shape
        self.n_components = n_components
        self.n_bands = n_bands

        # Shared linear projection  W_enc  (n_components, input_dim)
        self.weight = nn.Parameter(torch.empty(n_components, input_shape, device=device))
        nn.init.xavier_uniform_(self.weight)
        # Per-band bias  b_band  (n_bands, n_components)
        self.band_bias = nn.Parameter(torch.zeros(n_bands, n_components, device=device))
        self.norm_layer = norm_layer(n_components)
        self.final_activation = output_activation()

    def _get_band_indices(self, lat: torch.Tensor) -> torch.Tensor:
        band_idx = torch.ceil((lat + 90) / 180 * self.n_bands).long() - 1
        return band_idx.clamp(0, self.n_bands - 1)

    def forward(
        self,
        x: torch.Tensor,  # (B, input_dim)
        lat: torch.Tensor,  # (B,) long
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        band_idx = self._get_band_indices(lat.squeeze(-1))  # (B,)

        # Linear projection
        pre_codes = x @ self.weight.T  # (B, n_components)

        # Add per-band bias via gather
        b = self.band_bias[band_idx]  # (B, n_components)
        pre_codes = pre_codes + b

        pre_codes = self.norm_layer(pre_codes)
        codes = self.final_activation(pre_codes)
        return pre_codes, codes


class BandTopKSAE(SAE):
    """
    Top-k Sparse SAE.

    The Top-k Sparse Autoencoder is a sparse autoencoder that enforces sparsity
    by keeping only the k largest activations in the latent representation.

             z = {zi if i in top_k_indices(z),
                  0  otherwise}.
             and x_hat = zD.

    For more information, see:
        - "Scaling and evaluating sparse autoencoders"
            by Gao et al. (2024), https://arxiv.org/abs/2406.04093v1
    """

    def __init__(
        self,
        input_shape: int,
        nb_concepts: int,
        top_k: Optional[int] = None,
        dictionary_params: nn.Parameter = None,
        n_bands: int = 9,
        device: str = "cpu",
    ):

        encoder_module = GeoLinearEncoder(input_shape, nb_concepts, n_bands=n_bands, device=device)
        assert isinstance(input_shape, (int, tuple, list))
        if isinstance(top_k, int):
            assert top_k > 0

        super().__init__(input_shape, nb_concepts, encoder_module, dictionary_params, device)

        self.top_k = top_k if top_k is not None else max(nb_concepts // 10, 1)

    def encode(self, x: torch.Tensor, lat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input data to latent representation.
        """
        pre_codes, codes = self.encoder(x, lat)

        z_topk = torch.topk(codes, self.top_k, dim=-1)
        z_topk = torch.zeros_like(codes).scatter(-1, z_topk.indices, z_topk.values)

        return pre_codes, z_topk

    def forward(self, x: torch.Tensor, lat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pre_codes, codes = self.encode(x, lat)

        x_reconstructed = self.decode(codes)

        return pre_codes, codes, x_reconstructed
