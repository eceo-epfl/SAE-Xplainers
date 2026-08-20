
import os
from typing import Optional

from einops import rearrange, repeat
from einops import rearrange
import numpy as np
from pytorch_lightning import LightningModule
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.proto.module_proto_clim import ProtoClimateNetModule
from src.train.process_utils import downscale_raw_data, extract_topk_attn, spatial_stats_uniform_window

def save_codes_raw_to_npy(model: LightningModule, sae: LightningModule, dataloader: DataLoader,
                          output_path: os.PathLike, spatial_mode: Optional[os.PathLike] = None,
                          flag_down: bool = True, flag_code: bool = True, flag_raw: bool = True,**down_kwargs) -> os.PathLike:
    model.eval()
    if sae is not None:
        sae.eval()
    first = True

    if isinstance(model, ProtoClimateNetModule) and model.hparams.test_img_size != (model.proto.features.img_size, model.proto.features.img_size):
        print(f"Interpolating positional embeddings to test image size {model.hparams.test_img_size}")
        model._interpolate_climax_pos_embed(
            model.proto.features,
            new_img_size=model.hparams.test_img_size
        )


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
                        topk_indices = extract_topk_attn(model, batch, topk=3 if spatial_mode == "attn" else 20) # 20 represent 5% of the patches
                        topk_indices = rearrange(topk_indices, 'n th tw k -> n k th tw')
                        flat_raw_data = rearrange(raw_data, 'n c th tw -> n c (th tw)')
                        flat_raw_data = repeat(flat_raw_data, 'n c t -> n c t th tw', th=topk_indices.shape[-2], tw=topk_indices.shape[-1])
                        topk_indices = repeat(topk_indices, 'n k th tw -> n c k th tw', c=flat_raw_data.shape[1])
                        attn_data = torch.gather(flat_raw_data, dim=2, index=topk_indices)

                        # Aggregate attention data if required
                        if spatial_mode == "attn_stats":
                            # NaN values already processed in downscaling
                            mean_k = torch.mean(attn_data, dim=2)
                            max_k = torch.max(attn_data, dim=2).values
                            min_k  = torch.min(attn_data,  dim=2).values
                            attn_data = torch.stack([mean_k, max_k, min_k], dim=2)

                        #attn_data = rearrange(attn_data, 'n c k th tw -> n (c k) th tw')
                        attn_data = rearrange(attn_data, 'n c k th tw -> n (k c) th tw')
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
                    loc = torch.nn.functional.interpolate(loc, size=(int(model.proto.features.img_size[0] / model.proto.features.patch_size), int(model.proto.features.img_size[1] / model.proto.features.patch_size)), mode="bilinear")
                    loc = rearrange(loc, 'n d h w -> (n h w) d')
                    feats = rearrange(feats, 'n d l -> (n l) d')
                    latitude, longitude = loc[:, -2].reshape(-1, 1), loc[:, -1].reshape(-1, 1)
                    sae_output = sae(feats, latitude, longitude)
                    codes = sae_output[1]
                    codes = rearrange(codes, '(n h w) d -> n d h w', n=raw_data.shape[0], h=int(model.proto.features.img_size[0] / model.proto.features.patch_size), w=int(model.proto.features.img_size[1] / model.proto.features.patch_size))
                else:
                    codes = feats
                codes = codes.cpu().numpy()

            if first:
                name_ext = "" if spatial_mode is None else f"-{spatial_mode}"
                memmap = np.lib.format.open_memmap(output_path + "-codes.npy", mode='w+',
                                                   dtype=codes.dtype, shape=(len(dataloader.dataset),) + codes.shape[1:]) if flag_code else None
                suffix = "-down" if flag_down else ""
                memmap_raw = np.lib.format.open_memmap(output_path + f"{name_ext}-raw{suffix}.npy", mode='w+',
                                                       dtype=raw_data.dtype, shape=(len(dataloader.dataset),) + raw_data.shape[1:]) if flag_raw else None
                first = False

            start = batch_idx * dataloader.batch_size
            end = start + (raw_data.shape[0] if flag_raw else codes.shape[0] if flag_code else dataloader.batch_size)
            if flag_code:
                memmap[start:end] = codes
            if flag_raw:
                memmap_raw[start:end] = raw_data

    return output_path