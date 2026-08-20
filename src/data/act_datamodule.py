from typing import Dict, List, Optional, Union

import numpy as np
import torch
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, TensorDataset

from src.data.dataset import GeoNpyActivationDataset, NpyActivationDataset


class ActDataModule(LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        train_features: torch.Tensor,
        val_features: Optional[torch.Tensor] = None,
        test_features: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.train_features = train_features
        self.val_features = val_features
        self.test_feaures = test_features

    def train_dataloader(self, num_workers: int = 8) -> DataLoader:
        return DataLoader(
            TensorDataset(self.train_features), batch_size=self.batch_size, shuffle=True, num_workers=num_workers
        )

    def val_dataloader(self, num_workers: int = 8) -> Union[DataLoader, List]:
        if self.val_features is not None:
            return DataLoader(
                TensorDataset(self.val_features), batch_size=self.batch_size, shuffle=False, num_workers=num_workers
            )
        else:
            return []

    def test_dataloader(self, num_workers: int = 8) -> Union[DataLoader, List]:
        if self.val_features is not None:
            return DataLoader(
                TensorDataset(self.test_feaures), batch_size=self.batch_size, shuffle=False, num_workers=num_workers
            )
        else:
            return []


class NpyActDataModule(LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        train_npy_path: str,
        val_npy_path: Optional[str] = None,
        test_npy_path: Optional[str] = None,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.train_npy_path = train_npy_path
        self.val_npy_path = val_npy_path
        self.test_npy_path = test_npy_path

    def train_dataloader(self, num_workers: int = 8) -> DataLoader:
        dataset = NpyActivationDataset(self.train_npy_path)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)

    def val_dataloader(self, num_workers: int = 8) -> Union[DataLoader, List]:
        if self.val_npy_path is not None:
            dataset = NpyActivationDataset(self.val_npy_path)
            return DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)
        else:
            return []

    def test_dataloader(self, num_workers: int = 8) -> Union[DataLoader, List]:
        if self.test_npy_path is not None:
            dataset = NpyActivationDataset(self.test_npy_path)
            return DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)
        else:
            return []


class GeoNpyActDataModule(LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        train_npy_path: str,
        train_loc_path: str,
        train_label_path: Optional[str] = None,
        val_npy_path: Optional[str] = None,
        val_loc_path: Optional[str] = None,
        val_label_path: Optional[str] = None,
        test_npy_path: Optional[str] = None,
        test_loc_path: Optional[str] = None,
        test_label_path: Optional[str] = None,
        class_weight: Dict[int, float] = None,
    ):
        super().__init__()
        self.batch_size = batch_size
        self.train_npy_path = train_npy_path
        self.train_loc_path = train_loc_path
        self.train_label_path = train_label_path
        self.val_npy_path = val_npy_path
        self.val_loc_path = val_loc_path
        self.val_label_path = val_label_path
        self.test_npy_path = test_npy_path
        self.test_loc_path = test_loc_path
        self.test_label_path = test_label_path
        self.class_weight = class_weight

    def train_dataloader(self, num_workers: int = 8) -> DataLoader:
        dataset = GeoNpyActivationDataset(self.train_npy_path, self.train_loc_path, self.train_label_path)
        if self.class_weight is not None:
            y_train_resample = (
                np.argmax(dataset.labels, axis=1)
                if (len(dataset.labels.shape) > 1) and (dataset.labels.shape[1] > 1)
                else dataset.labels
            )
            samples_weight = np.array([float(self.class_weight[int(t)]) for t in y_train_resample])
            samples_weight = torch.from_numpy(samples_weight)
            sampler = torch.utils.data.WeightedRandomSampler(samples_weight, len(samples_weight), replacement=True)
            return DataLoader(dataset, batch_size=self.batch_size, sampler=sampler, num_workers=num_workers)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=num_workers)

    def val_dataloader(self, num_workers: int = 8) -> Union[DataLoader, List]:
        if self.val_npy_path is not None:
            dataset = GeoNpyActivationDataset(self.val_npy_path, self.val_loc_path, self.val_label_path)
            return DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)
        else:
            return []

    def test_dataloader(self, num_workers: int = 8) -> Union[DataLoader, List]:
        if self.test_npy_path is not None:
            dataset = GeoNpyActivationDataset(self.test_npy_path, self.test_loc_path, self.test_label_path)
            return DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=num_workers)
        else:
            return []
