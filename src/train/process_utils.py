"""Utility functions for Processing data"""

import os
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from pytorch_lightning import LightningModule
from scipy.ndimage import zoom
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.downstream.module_clim import ClimateNetModule


def spatial_stats_uniform_window(x: torch.Tensor, window_size: int = 4) -> torch.Tensor:

    N, C, H, W = x.shape
    pad = window_size // 2

    # Mask of valid values
    mask = (~torch.isnan(x)).float()
    x_filled = torch.where(mask.bool(), x, torch.zeros_like(x))

    # Kernel of ones (not normalized!)
    kernel = torch.ones((C, 1, window_size, window_size), device=x.device)

    # Pad input and mask
    x_pad = F.pad(x_filled, (pad, pad, pad, pad), mode="reflect")
    mask_pad = F.pad(mask, (pad, pad, pad, pad), mode="reflect")

    # Sum over window
    sum_x = F.conv2d(x_pad, kernel, groups=C)
    count = F.conv2d(mask_pad, kernel, groups=C)
    count = torch.clamp(count, min=1e-6)  # avoid divide by zero

    # Mean
    mean = sum_x / count

    # Variance / std
    x_centered = x_filled - mean
    var = F.conv2d(F.pad(x_centered**2, (pad, pad, pad, pad), mode="reflect"), kernel, groups=C) / count
    std = torch.sqrt(var + 1e-6)

    # Max / Min ignoring NaNs
    x_for_max = torch.where(mask.bool(), x, torch.full_like(x, -float("inf")))
    x_pad_max = F.pad(x_for_max, (pad, pad, pad, pad), mode="reflect")
    max_vals = F.max_pool2d(x_pad_max, kernel_size=window_size, stride=1)

    x_for_min = torch.where(mask.bool(), x, torch.full_like(x, float("inf")))
    x_pad_min = F.pad(x_for_min, (pad, pad, pad, pad), mode="reflect")
    min_vals = -F.max_pool2d(-x_pad_min, kernel_size=window_size, stride=1)

    # Concatenate along channel
    # stats = torch.cat([mean, std, max_vals, min_vals], dim=1)
    stats = torch.cat([mean], dim=1)
    return stats


def extract_topk_attn(
    model: LightningModule, batch: Dict[str, torch.Tensor], topk: int = 4, chunk_size: int = 1024
) -> torch.Tensor:

    model.eval()
    x_local = batch["x_local"].to(model.device)
    B, C, H, W = x_local.shape
    patch = model.net.patch_size
    variables = model.net.default_vars
    predict_ranges = torch.ones(x_local.shape[0]).to(torch.long) * model.target_shift
    lead_times = model.hparams.hrs_each_step * predict_ranges / 100
    lead_times = lead_times.to(x_local.dtype)
    lead_times = lead_times.to(x_local.device)

    with torch.no_grad():

        x = x_local

        ######### Code in ClimaX Prior to the Blocks
        if isinstance(variables, list):
            variables = tuple(variables)

        # tokenize each variable separately
        embeds = []
        var_ids = model.net.get_var_ids(variables, x.device)

        if model.net.parallel_patch_embed:
            x = model.net.token_embeds(x, var_ids)  # B, V, L, D
        else:
            for i in range(len(var_ids)):
                id = var_ids[i]
                embeds.append(model.net.token_embeds[id](x[:, i : i + 1]))
            x = torch.stack(embeds, dim=1)  # B, V, L, D

        # add variable embedding
        var_embed = model.net.get_var_emb(model.net.var_embed, variables)
        x = x + var_embed.unsqueeze(2)  # B, V, L, D

        # variable aggregation
        x = model.net.aggregate_variables(x)  # B, L, D

        # add pos embedding
        x = x + model.net.pos_embed

        # add lead time embedding
        lead_time_emb = model.net.lead_time_embed(lead_times.unsqueeze(-1))  # B, D
        lead_time_emb = lead_time_emb.unsqueeze(1)
        x = x + lead_time_emb  # B, L, D

        x = model.net.pos_drop(x)

        N = x.shape[1]
        num_layers = len(model.net.blocks)
        th = H // patch
        tw = W // patch

        final_topk_chunks = [torch.zeros(B, 0, N, device=x.device) for _ in range((N + chunk_size - 1) // chunk_size)]
        x_layer = x

        for blk in model.net.blocks:
            attn_mod = blk.attn

            # compute QKV once
            qkv = attn_mod.qkv(x_layer)
            qkv = qkv.reshape(B, N, 3, attn_mod.num_heads, -1)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q_all, k_all = qkv[0], qkv[1]
            scale = attn_mod.scale

            # loop over chunks
            for i, start in enumerate(range(0, N, chunk_size)):
                end = min(start + chunk_size, N)
                q = q_all[:, :, start:end, :]
                k = k_all[:, :, :, :]

                scores = torch.matmul(q, k.transpose(-2, -1))  # FP16 matmul
                scores *= scale
                scores = scores.softmax(dim=-1)
                scores = scores.mean(dim=1)  # avg heads

                if final_topk_chunks[i].shape[1] == 0:
                    final_topk_chunks[i] = scores
                else:
                    final_topk_chunks[i] += scores

            x_layer = blk(x_layer)

        # after all layers
        for i in range(len(final_topk_chunks)):
            final_topk_chunks[i] /= num_layers
            final_topk_chunks[i] = final_topk_chunks[i]

        topk_idx_list = [torch.topk(chunk, k=topk, dim=-1)[1] for chunk in final_topk_chunks]
        topk_idx = torch.cat(topk_idx_list, dim=1).detach().cpu()
        topk_idx = rearrange(topk_idx, "b (th tw) k -> b th tw k", th=th, tw=tw)

    return topk_idx


def save_activations_to_npy(model: LightningModule, dataloader: DataLoader, output_path: os.PathLike) -> os.PathLike:
    model.eval()
    first = True

    # MANUAL replacement for on_predict_start
    if isinstance(model, ClimateNetModule) and model.hparams.test_img_size != (model.net.img_size, model.net.img_size):
        print(f"Interpolating positional embeddings to test image size {model.hparams.test_img_size}")
        model._interpolate_climax_pos_embed(model.net, new_img_size=model.hparams.test_img_size)
    with torch.no_grad():
        for batch_idx, batch in tqdm(enumerate(dataloader), desc="Saving Act data", total=len(dataloader)):
            batch = {key: value.to(model.device) for key, value in batch.items()}
            loc = batch["raw_x_local"][:, -2:]
            feats = model.predict_step(batch, batch_idx)
            loc = torch.nn.functional.interpolate(
                loc,
                size=(
                    int(model.net.img_size[0] / model.net.patch_size),
                    int(model.net.img_size[1] / model.net.patch_size),
                ),
                mode="bilinear",
            )
            loc = rearrange(loc, "n d h w -> (n h w) d")
            loc = loc.cpu().numpy()
            num_patch = feats.shape[-1]
            feats = rearrange(feats, "n d l -> (n l) d")
            feats = feats.cpu().numpy()
            if first:
                shape = (len(dataloader.dataset) * num_patch,) + feats.shape[1:]
                shape_loc = (len(dataloader.dataset) * num_patch,) + loc.shape[1:]
                dtype = feats.dtype
                dtype_loc = loc.dtype
                memmap = np.lib.format.open_memmap(output_path + "-act.npy", mode="w+", dtype=dtype, shape=shape)
                memmap_loc = np.lib.format.open_memmap(
                    output_path + "-loc.npy", mode="w+", dtype=dtype_loc, shape=shape_loc
                )
                first = False

            start = batch_idx * dataloader.batch_size * num_patch
            end = start + feats.shape[0]
            memmap[start:end] = feats
            memmap_loc[start:end] = loc

    return output_path


# TODO: Here 0 is propagated
def downscale_raw_data(
    x: Union[np.ndarray, torch.Tensor], zoom_factor: int = 0.25, min_nan: float = -1
) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        x = x.cpu().numpy()

    mask = np.isnan(x)
    x = zoom(np.nan_to_num(x, nan=0.0), (1, 1, zoom_factor, zoom_factor), order=1)
    mask = zoom(mask.astype(float), (1, 1, zoom_factor, zoom_factor), order=0) > 0.5
    x[mask] = min_nan

    return torch.from_numpy(x)


def save_codes_raw_to_npy(
    model: LightningModule,
    sae: LightningModule,
    dataloader: DataLoader,
    output_path: os.PathLike,
    spatial_mode: Optional[os.PathLike] = None,
    flag_down: bool = True,
    flag_code: bool = True,
    flag_raw: bool = True,
    **down_kwargs,
) -> os.PathLike:
    model.eval()
    if sae is not None:
        sae.eval()
    first = True

    if isinstance(model, ClimateNetModule) and model.hparams.test_img_size != (model.net.img_size, model.net.img_size):
        print(f"Interpolating positional embeddings to test image size {model.hparams.test_img_size}")
        model._interpolate_climax_pos_embed(model.net, new_img_size=model.hparams.test_img_size)

    with torch.no_grad():
        for batch_idx, batch in tqdm(enumerate(dataloader), desc="Saving Codes and Raw data", total=len(dataloader)):
            raw_data = None
            if flag_raw:
                raw_data = batch["raw_x_local"]
                if flag_down:
                    raw_data = downscale_raw_data(raw_data, **down_kwargs)

                if spatial_mode is not None:
                    if spatial_mode == "window_stats":
                        stats_window_3 = spatial_stats_uniform_window(raw_data, window_size=3)
                        stats_window_9 = spatial_stats_uniform_window(raw_data, window_size=9)
                        raw_data = torch.cat([raw_data, stats_window_3, stats_window_9], dim=1)
                    elif spatial_mode == "attn" or spatial_mode == "attn_stats":
                        assert flag_down, "Attention-based spatial mode requires downscaling."
                        topk_indices = extract_topk_attn(
                            model, batch, topk=3 if spatial_mode == "attn" else 20
                        )  # 20 represent 5% of the patches
                        topk_indices = rearrange(topk_indices, "n th tw k -> n k th tw")
                        flat_raw_data = rearrange(raw_data, "n c th tw -> n c (th tw)")
                        flat_raw_data = repeat(
                            flat_raw_data, "n c t -> n c t th tw", th=topk_indices.shape[-2], tw=topk_indices.shape[-1]
                        )
                        topk_indices = repeat(topk_indices, "n k th tw -> n c k th tw", c=flat_raw_data.shape[1])
                        attn_data = torch.gather(flat_raw_data, dim=2, index=topk_indices)

                        # Aggregate attention data if required
                        if spatial_mode == "attn_stats":
                            # NaN values already processed in downscaling
                            mean_k = torch.mean(attn_data, dim=2)
                            max_k = torch.max(attn_data, dim=2).values
                            min_k = torch.min(attn_data, dim=2).values
                            attn_data = torch.stack([mean_k, max_k, min_k], dim=2)

                        # attn_data = rearrange(attn_data, 'n c k th tw -> n (c k) th tw')
                        attn_data = rearrange(attn_data, "n c k th tw -> n (k c) th tw")
                        raw_data = torch.cat([raw_data, attn_data], dim=1)
                    else:
                        raise NotImplementedError(f"Spatial mode {spatial_mode} not implemented.")

                raw_data = raw_data.cpu().numpy()

            codes = None
            if flag_code:
                batch = {key: value.to(model.device) for key, value in batch.items()}
                feats = model.predict_step(batch, batch_idx)
                if sae is not None:
                    loc = batch["raw_x_local"][:, -2:]
                    loc = torch.nn.functional.interpolate(
                        loc,
                        size=(
                            int(model.net.img_size[0] / model.net.patch_size),
                            int(model.net.img_size[1] / model.net.patch_size),
                        ),
                        mode="bilinear",
                    )
                    loc = rearrange(loc, "n d h w -> (n h w) d")
                    feats = rearrange(feats, "n d l -> (n l) d")
                    latitude, longitude = loc[:, -2].reshape(-1, 1), loc[:, -1].reshape(-1, 1)
                    sae_output = sae(feats, latitude, longitude)
                    codes = sae_output[1]
                    codes = rearrange(
                        codes,
                        "(n h w) d -> n d h w",
                        n=raw_data.shape[0],
                        h=int(model.net.img_size[0] / model.net.patch_size),
                        w=int(model.net.img_size[1] / model.net.patch_size),
                    )
                else:
                    codes = feats
                codes = codes.cpu().numpy()

            if first:
                name_ext = "" if spatial_mode is None else f"-{spatial_mode}"
                memmap = (
                    np.lib.format.open_memmap(
                        output_path + "-codes.npy",
                        mode="w+",
                        dtype=codes.dtype,
                        shape=(len(dataloader.dataset),) + codes.shape[1:],
                    )
                    if flag_code
                    else None
                )
                suffix = "-down" if flag_down else ""
                memmap_raw = (
                    np.lib.format.open_memmap(
                        output_path + f"{name_ext}-raw{suffix}.npy",
                        mode="w+",
                        dtype=raw_data.dtype,
                        shape=(len(dataloader.dataset),) + raw_data.shape[1:],
                    )
                    if flag_raw
                    else None
                )
                first = False

            start = batch_idx * dataloader.batch_size
            end = start + (raw_data.shape[0] if flag_raw else codes.shape[0] if flag_code else dataloader.batch_size)
            if flag_code:
                memmap[start:end] = codes
            if flag_raw:
                memmap_raw[start:end] = raw_data

    return output_path


def save_labels_to_npy(dataloader: DataLoader, output_path: os.PathLike, size: Tuple[int] = None) -> os.PathLike:
    first = True
    for batch_idx, batch in tqdm(enumerate(dataloader), desc="Saving Labels", total=len(dataloader)):
        target_data = batch["y_local"]
        if size is not None:
            # Add channel dimension for interpolation
            if target_data.dim() == 3:  # (N, H, W)
                target_data = target_data.unsqueeze(1)  # (N, 1, H, W)
            target_data = torch.nn.functional.interpolate(target_data.float(), size=size, mode="nearest")
            target_data = target_data.round().long()
            # Remove channel dimension after interpolation
            if target_data.shape[1] == 1:
                target_data = target_data.squeeze(1)  # (N, H, W)
        h, w = target_data.shape[-2], target_data.shape[-1]
        target_data = rearrange(target_data, "n h w -> (n h w)")
        target_data = target_data.cpu().numpy()
        if first:
            shape = (len(dataloader.dataset) * h * w,)
            dtype = target_data.dtype
            memmap = np.lib.format.open_memmap(output_path + "-labels.npy", mode="w+", dtype=dtype, shape=shape)
            first = False
        start = batch_idx * dataloader.batch_size * h * w
        end = start + target_data.shape[0]
        memmap[start:end] = target_data

    return output_path


def stratified_sample_by_distribution(values: np.ndarray, sample_size: float, n_bins: int = 10, random_state: int = 42):

    bin_edges = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
    bin_ids = np.digitize(values, bin_edges)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=random_state)
    idx, _ = next(sss.split(np.zeros_like(values), bin_ids))

    return idx
