from typing import Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from torch.utils.data import Dataset


class NpyActivationDataset(Dataset):
    def __init__(self, npy_path):
        self.data = np.load(npy_path, mmap_mode="r")

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx) -> torch.Tensor:
        return torch.from_numpy(self.data[idx].copy())


class GeoNpyActivationDataset(Dataset):
    def __init__(self, npy_path: str, geo_path: str, label_path: str = None):
        self.data = np.load(npy_path, mmap_mode="r")
        self.geo_loc = np.load(geo_path, mmap_mode="r")
        if label_path is not None:
            self.labels = np.load(label_path, mmap_mode="r")
        else:
            self.labels = None

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        if self.labels is not None:
            return {
                "data": torch.from_numpy(self.data[idx].copy()),
                "latitude": torch.from_numpy(
                    self.geo_loc[idx, 0]
                    .copy()
                    .reshape(
                        1,
                    )
                ),
                "longitude": torch.from_numpy(
                    self.geo_loc[idx, 1]
                    .copy()
                    .reshape(
                        1,
                    )
                ),
                "label": torch.from_numpy(
                    self.labels[idx]
                    .copy()
                    .reshape(
                        1,
                    )
                ),
            }

        return {
            "data": torch.from_numpy(self.data[idx].copy()),
            "latitude": torch.from_numpy(
                self.geo_loc[idx, 0]
                .copy()
                .reshape(
                    1,
                )
            ),
            "longitude": torch.from_numpy(
                self.geo_loc[idx, 1]
                .copy()
                .reshape(
                    1,
                )
            ),
        }


class DynamicDownsampleDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, ratio: float = 0.5, seed: int = 42):
        self.X_full = X
        self.y_full = y
        self.down_ratio = ratio
        self.seed = seed
        self.resample()

    def resample(self, epoch: Optional[int] = None):
        seed = self.seed if epoch is None else self.seed + epoch
        X_sub, _, y_sub, _ = train_test_split(
            self.X_full, self.y_full, train_size=1.0 / self.down_ratio, stratify=self.y_full, random_state=seed
        )
        X_sub, y_sub = shuffle(X_sub, y_sub, random_state=seed)  # Check if works with this
        self.X, self.y = X_sub, y_sub

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx) -> Tuple[torch.Tensor]:
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])
