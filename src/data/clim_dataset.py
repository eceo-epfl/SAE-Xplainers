"""Code from https://github.com/andregraubner/ClimateNet and Adapted"""

from collections import defaultdict
from copy import deepcopy
from os import listdir, path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import xarray as xr
from matplotlib.pylab import sample
from torch.utils.data import Dataset


class ClimateDataset(Dataset):
    """
    The basic Climate Dataset class.
    """

    def __init__(
        self,
        path: str,
        input_vars: List[str],
        positional_vars: List[str] = [],
        fields: Optional[None] = None,
        norm_pos: bool = False,
        mode_int: bool = False,
        transform: Callable = None,
    ):
        self.path = path
        self.files = [f for f in sorted(listdir(self.path)) if f[-3:] == ".nc"]
        self.length = len(self.files)
        self.input_vars = input_vars
        self.positional_vars = positional_vars
        if fields is not None:
            self.fields = fields
        else:
            self.fields = defaultdict(lambda: {"mean": 0.0, "std": 0.0})
            self._compute_stats()
        self.norm_pos = norm_pos
        self.mode_int = mode_int
        self.transform = transform

    def __len__(self) -> int:
        return self.length

    def _compute_stats(self):
        for file in self.files:
            dataset = xr.load_dataset(path.join(self.path, file))
            for variable_name in self.input_vars:
                var = dataset[variable_name].values
                mean = np.mean(var)
                self.fields[variable_name]["mean"] += mean / self.length

        for file in self.files:
            dataset = xr.load_dataset(path.join(self.path, file))
            for variable_name in self.input_vars:
                var = dataset[variable_name].values
                std = np.std(var)
                self.fields[variable_name]["std"] += std / self.length

    def normalize(self, features: xr.DataArray, pos: np.ndarray = None) -> Tuple[xr.DataArray, np.ndarray]:
        for variable_name, stats in self.fields.items():
            features.loc[dict(variable=variable_name)] = (features.sel(variable=variable_name) - stats["mean"]) / stats[
                "std"
            ]

        if self.norm_pos and pos is not None:
            pos = pos - pos.mean(axis=(1, 2), keepdims=True)
            pos = pos / pos.std(axis=(1, 2), keepdims=True)

        return features, pos

    def get_features(self, dataset: xr.Dataset) -> Tuple[np.ndarray, np.ndarray]:
        features = dataset[list(self.fields)].to_array()

        if len(self.positional_vars) > 1:
            lat = dataset["lat"].values
            lon = dataset["lon"].values
            lon2d, lat2d = np.meshgrid(lon, lat)
            pos = np.stack([lat2d, lon2d], axis=0)
        elif len(self.positional_vars) == 1:
            raise NotImplementedError("Single positional variable not implemented.")
        else:
            pos = None

        if self.mode_int:
            raw_features = deepcopy(features)
            raw_pos = deepcopy(pos) if pos is not None else None
            raw_features = raw_features.transpose("time", "variable", "lat", "lon")
            raw_features = (
                np.concatenate([raw_features.values, raw_pos[np.newaxis, ...]], axis=1)
                if raw_pos is not None
                else raw_features.values
            )
        else:
            raw_features = None

        features, pos = self.normalize(features, pos)
        features = features.transpose("time", "variable", "lat", "lon")
        features = (
            np.concatenate([features.values, pos[np.newaxis, ...]], axis=1) if pos is not None else features.values
        )
        return features, raw_features

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        file_path: str = path.join(self.path, self.files[idx])
        dataset = xr.load_dataset(file_path)

        inputs, raw_inputs = self.get_features(dataset)
        target = dataset["LABELS"].values
        inputs = np.nan_to_num(inputs, nan=-1)
        target = np.nan_to_num(target, nan=0)
        masks = np.isnan(inputs)

        inputs = inputs.squeeze(0).astype(np.float32)  # remove time dimension
        masks = masks.squeeze(0)  # remove time dimension
        masks = np.all(masks, axis=0)  # combine variable masks
        target = target.astype(np.int64)
        raw_inputs = raw_inputs.squeeze(0).astype(np.float32) if raw_inputs is not None else None

        sample = {
            "x_local": inputs,
            "x_local_mask": masks,
            "y_local": target,
        }

        if self.mode_int:
            sample["raw_x_local"] = raw_inputs

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
