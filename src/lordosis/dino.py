"""DINOv2 patch extraction and spatial regression head."""

import os
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from lordosis.config import PROJECT_ROOT
from lordosis.data import model_input
from lordosis.preprocess import SLICES

CACHE = PROJECT_ROOT / "cache"
SHAPE = (768, 37, 37)


LAYERS = ("last", "fourth", "eighth", "mean4")


def head(dropout: float, width: int = 256) -> nn.Sequential:
    """Regress one standardized angle from a spatial patch grid."""
    return nn.Sequential(
        nn.Conv2d(768, width, 3, padding=1),
        nn.BatchNorm2d(width),
        nn.ReLU(),
        nn.Conv2d(width, width // 2, 3, stride=2, padding=1),
        nn.BatchNorm2d(width // 2),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(width // 2, 1),
    )


def patches(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Remove CLS and restore row-major patch order."""
    if images.shape[1:] != (3, 518, 518):
        raise ValueError("Expected 518 square RGB input")
    tokens = backbone(pixel_values=images).last_hidden_state[:, 1:]
    if tokens.shape != (len(images), 37 * 37, 768):
        raise ValueError("Unexpected patch tokens")
    return tokens.transpose(1, 2).reshape(len(images), *SHAPE).contiguous()


def pretrained(cfg: dict) -> nn.Module:
    """Load the pinned ViT from the shared model cache."""
    return deepcopy(_base(cfg["revision"]))


@lru_cache(maxsize=1)
def _base(revision: str) -> nn.Module:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import Dinov2Model

    return Dinov2Model.from_pretrained(
        "facebook/dinov2-base",
        revision=revision,
        local_files_only=True,
        cache_dir=str(CACHE / "hf/hub"),
    )


class FineTuned(nn.Module):
    """Compute patches on each forward pass and adapt the final two blocks."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.backbone = pretrained(cfg).requires_grad_(False)
        self.backbone.encoder.layer[-2:].requires_grad_(True)
        self.backbone.layernorm.requires_grad_(True)
        self.fc = head(cfg["dropout"], cfg.get("width", 256))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.fc(patches(self.backbone, images))


def feature_path(alias: str, cfg: dict) -> Path:
    """Invalidate features when the slice or pretrained revision changes."""
    digest = sha256((SLICES / f"{alias}.npy").read_bytes()).hexdigest()
    folder = CACHE / "dino_v1" / cfg["revision"]
    if cfg.get("layer", "last") != "last":
        folder = folder / cfg["layer"]
    return folder / f"{alias}_{digest}.npy"


def layer_grid(states: tuple, layer: str, norm: nn.Module) -> torch.Tensor:
    """Apply the same output normalization to each selected block."""
    indices = {"fourth": [-4], "eighth": [-8], "mean4": range(-4, 0), "last": [-1]}
    tokens = torch.stack([norm(states[i][:, 1:]) for i in indices[layer]]).mean(0)
    return tokens.transpose(1, 2).reshape(-1, *SHAPE)


@torch.no_grad()
def prepare_layers(rows: pd.DataFrame, cfg: dict) -> dict:
    """Share one offline forward pass across missing layers for each image."""
    if (
        cfg["augment"] != "none"
        or cfg["size"] != 518
        or not rows.split.eq("train").all()
    ):
        raise ValueError("Expected unaugmented development images at 518")
    backbone = None
    counts = dict.fromkeys(LAYERS, 0)
    for alias in rows.alias:
        paths = {name: feature_path(alias, dict(cfg, layer=name)) for name in LAYERS}
        states = None
        for name, path in paths.items():
            if path.exists():
                load_feature(path)
                continue
            if backbone is None:
                backbone = pretrained(cfg).requires_grad_(False).eval().cuda()
            if states is None:
                image = model_input(np.load(SLICES / f"{alias}.npy"), 518)
                states = backbone(
                    pixel_values=image[None].cuda(), output_hidden_states=True
                ).hidden_states
            grid = layer_grid(states, name, backbone.layernorm)[0]
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, grid.cpu().numpy())
            load_feature(tmp)
            tmp.replace(path)
            counts[name] += 1
    return counts


def load_feature(path: Path) -> torch.Tensor:
    x = np.load(path)
    if x.shape != SHAPE or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Invalid cached patch grid")
    return torch.from_numpy(x)


@torch.no_grad()
def prepare(rows: pd.DataFrame, cfg: dict) -> dict:
    """Extract each missing development grid once, independent of targets."""
    if (
        cfg["augment"] != "none"
        or cfg["size"] != 518
        or not rows.split.eq("train").all()
    ):
        raise ValueError("Expected unaugmented development images at 518")
    torch.manual_seed(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    backbone = None
    created = 0
    for alias in rows.alias:
        path = feature_path(alias, cfg)
        if not path.exists():
            if backbone is None:
                backbone = pretrained(cfg).requires_grad_(False).eval().cuda()
            image = model_input(np.load(SLICES / f"{alias}.npy"), cfg["size"])
            grid = patches(backbone, image[None].cuda())[0].cpu().numpy()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, grid)
            load_feature(tmp)
            tmp.replace(path)
            created += 1
        else:
            load_feature(path)
    return {
        "count": len(rows),
        "shape": list(SHAPE),
        "created": created,
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
        "seconds": perf_counter() - start,
    }


def samples(rows: pd.DataFrame, cfg: dict) -> list:
    """Pair cached grids with the current fold's original or shuffled targets."""
    return [
        (load_feature(feature_path(row.alias, cfg)), float(row.LL), row.alias)
        for row in rows.itertuples()
    ]
