import random
from typing import Dict

import numpy as np


class RandomCrop:
    def __init__(self, crop_h: int, crop_w: int):
        self.crop_h = crop_h
        self.crop_w = crop_w

    def __call__(self, sample: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        x = sample["x_local"]
        _, H, W = x.shape

        if H < self.crop_h or W < self.crop_w:
            raise ValueError("Crop size larger than input size")

        top = random.randint(0, H - self.crop_h)
        left = random.randint(0, W - self.crop_w)

        sample["x_local"] = x[:, top : top + self.crop_h, left : left + self.crop_w]
        sample["y_local"] = sample["y_local"][top : top + self.crop_h, left : left + self.crop_w]
        sample["x_local_mask"] = sample["x_local_mask"][top : top + self.crop_h, left : left + self.crop_w]

        if "raw_x_local" in sample:
            sample["raw_x_local"] = sample["raw_x_local"][:, top : top + self.crop_h, left : left + self.crop_w]

        return sample
