from pathlib import Path
from typing import Optional

from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from src.data.clim_dataset import ClimateDataset
from src.data.transform import RandomCrop


class ClimateDataModule(LightningDataModule):
    def __init__(
        self,
        ds_path: str = None,
        input_vars: list = [],
        positional_vars: list = [],
        log_transform_vars: list = [],
        batch_size: int = 64,
        num_workers: int = 8,
        pin_memory: bool = False,
        norm_pos: bool = False,
        mode_int: bool = False,
        train_img_size: Optional[int] = None,
    ):
        super().__init__()

        self.positional_vars = positional_vars
        self.log_transform_vars = log_transform_vars

        if len(log_transform_vars) > 0:
            raise NotImplementedError("log_transform_vars is not implemented in the current version.")

        self.input_vars = list(input_vars)
        self.save_hyperparameters(logger=False)
        self.ds_path = Path(ds_path)
        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.norm_pos = norm_pos
        self.mode_int = mode_int
        self.train_img_size = train_img_size

    def setup(self, stage: Optional[str] = None):
        if not self.data_train and not self.data_test:

            if self.train_img_size is not None:
                self.transform = RandomCrop(crop_h=self.train_img_size, crop_w=self.train_img_size)
            else:
                self.transform = None

            self.data_train = ClimateDataset(
                path=self.ds_path / "train",
                input_vars=self.input_vars,
                positional_vars=self.positional_vars,
                fields=None,
                norm_pos=self.norm_pos,
                mode_int=self.mode_int,
                transform=self.transform,
            )
            print(f"Train Dataset Size {len(self.data_train)}")

            self.data_val = ClimateDataset(
                path=self.ds_path / "test",
                input_vars=self.input_vars,
                positional_vars=self.positional_vars,
                fields=None,
                norm_pos=self.norm_pos,
                mode_int=self.mode_int,
                transform=self.transform,
            )
            print(f"Validation Dataset Size {len(self.data_val)}")

            self.data_test = ClimateDataset(
                path=self.ds_path / "test",
                input_vars=self.input_vars,
                positional_vars=self.positional_vars,
                fields=self.data_train.fields,
                norm_pos=self.norm_pos,
                mode_int=self.mode_int,
            )
            print(f"Test Dataset Size {len(self.data_test)}")

    def train_dataloader(self, shuffle: bool = True) -> DataLoader:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            persistent_workers=True,
        )

    def val_dataloader(self, shuffle: bool = True) -> DataLoader:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=shuffle,
            persistent_workers=True,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            persistent_workers=True,
        )
