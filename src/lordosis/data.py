"""Fold-aware loading of cached grayscale MRI slices."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import interpolate
from torch.utils.data import Dataset
from torchvision.transforms.functional import normalize

from lordosis.preprocess import SLICES, Light


def model_input(image: np.ndarray, size: int) -> torch.Tensor:
    """Replicate the resized image before channel-specific ImageNet scaling."""
    x = torch.from_numpy(image.astype(np.float32, copy=False))
    resized = interpolate(
        x[None, None], size=(size, size), mode="bilinear", align_corners=False
    )
    return normalize(
        resized[0].expand(3, -1, -1), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    )


class LordosisDataset(Dataset):
    """Use a development table joined to frozen assignments and a held-out fold."""

    def __init__(
        self,
        rows: pd.DataFrame,
        *,
        role: str,
        fold: int | None = None,
        size: int = 448,
        augment: str = "light",
        folder: Path = SLICES,
    ):
        if role not in {"train", "val", "test"} or augment not in {"none", "light"}:
            raise ValueError("Invalid dataset role or augmentation")
        if role == "test":
            selected = rows.split == "test"
        else:
            if fold not in range(5) and (role == "val" or fold is not None):
                raise ValueError("Invalid validation fold")
            dev = rows[rows.split == "train"]
            if not dev.fold.astype(str).isin(map(str, range(5))).all():
                raise ValueError("Invalid development assignment")
            held = rows.fold.astype(str) == str(fold)
            selected = (rows.split == "train") & (held if role == "val" else ~held)
        self.samples = list(
            rows.loc[selected, ["alias", "LL"]].itertuples(index=False, name=None)
        )
        self.folder = folder
        self.size = size
        self.augment = role == "train" and augment == "light"

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, float, str]:
        alias, ll = self.samples[index]
        image = np.load(self.folder / f"{alias}.npy").astype(np.float32)
        if self.augment:
            # Torch seeds each loader worker independently.
            image = Light.draw(
                np.random.default_rng(torch.randint(2**32, ()).item())
            ).apply(image)
        return model_input(image, self.size), float(ll), alias
