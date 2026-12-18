"""Fit one development fold and restore the lowest validation MAE checkpoint."""

import random
from functools import cache
from pathlib import Path
from time import perf_counter
from typing import TextIO

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from lordosis import dino
from lordosis.config import PROJECT_ROOT
from lordosis.data import LordosisDataset


@cache
def _resnet_weights() -> dict:
    """Keep immutable CPU weights and copy them into each fresh network."""
    torch.hub.set_dir(str(PROJECT_ROOT / "cache/torch"))
    return ResNet18_Weights.DEFAULT.get_state_dict(progress=False, check_hash=True)


def build_model(cfg: dict) -> tuple[nn.Module, torch.optim.Optimizer]:
    """Use separate AdamW rates for pretrained layers and the new head."""
    if cfg["model"] == "dino_frozen":
        model = dino.head(cfg["dropout"], cfg.get("width", 256)).cuda()
        return model, torch.optim.AdamW(
            model.parameters(), lr=cfg["head_lr"], weight_decay=cfg["weight_decay"]
        )
    if cfg["model"] == "dino_ft2":
        model = dino.FineTuned(cfg)
    elif cfg["model"] == "resnet18":
        model = resnet18(weights=None)
        model.load_state_dict(_resnet_weights())
        model.fc = nn.Linear(model.fc.in_features, 1)
        if cfg.get("dropout"):
            model.fc = nn.Sequential(nn.Dropout(cfg["dropout"]), model.fc)
    else:
        raise ValueError("Unknown model")
    model.cuda()
    backbone = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("fc.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone, "lr": cfg["backbone_lr"]},
            {"params": model.fc.parameters(), "lr": cfg["head_lr"]},
        ],
        weight_decay=cfg["weight_decay"],
    )
    return model, optimizer


def target_scale(train: pd.DataFrame) -> tuple[float, float]:
    """Fit the target transform only to training observations."""
    mean, sd = float(train.LL.mean()), float(train.LL.std(ddof=0))
    if not np.isfinite([mean, sd]).all() or sd <= 0:
        raise ValueError("Invalid training targets")
    return mean, sd


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, mean: float, sd: float, amp: bool
) -> pd.DataFrame:
    """Return unscaled predictions in degrees, keyed by alias."""
    model.eval()
    records = []
    for images, targets, aliases in loader:
        with torch.autocast("cuda", enabled=amp):
            output = model(images.cuda()).flatten()
        predictions = output.float().cpu() * sd + mean
        records.extend(
            zip(aliases, targets.tolist(), predictions.tolist(), strict=True)
        )
    frame = pd.DataFrame(records, columns=["alias", "ref", "pred"])
    if not np.isfinite(frame.pred).all():
        raise ValueError("Nonfinite predictions")
    return frame


def mae(frame: pd.DataFrame) -> float:
    return float((frame.pred - frame.ref).abs().mean())


def fit_fold(
    train: pd.DataFrame,
    val: pd.DataFrame,
    k: int,
    cfg: dict,
    folder: Path,
    log: TextIO,
    *,
    search: bool = False,
) -> dict:
    """Train with AMP and log online training and held-fold errors."""
    if "threads" in cfg:
        torch.set_num_threads(cfg["threads"])
    seed = cfg["seed"] + k
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    mean, sd = target_scale(train)
    frozen = cfg["model"] == "dino_frozen"
    if cfg["model"].startswith("dino_"):
        torch.cuda.reset_peak_memory_stats()
    model, optimizer = build_model(cfg)
    epochs = cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    amp = cfg["amp"]
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024)
    loss_fn = (
        nn.MSELoss()
        if cfg.get("loss") == "mse"
        else nn.SmoothL1Loss(beta=cfg.get("beta", 1.0))
    )

    def loader(rows: pd.DataFrame, training: bool = False) -> DataLoader:
        dataset = (
            dino.samples(rows, cfg)
            if frozen
            else LordosisDataset(
                rows,
                role="train" if training else "val",
                fold=k,
                size=cfg["size"],
                augment=cfg["augment"],
            )
        )
        return DataLoader(
            dataset,
            batch_size=cfg["batch_size"],
            shuffle=training,
            num_workers=cfg["num_workers"],
            pin_memory=cfg.get("pin_memory", False),
        )

    batches = loader(train, True)
    held = loader(val)
    best = float("inf")
    history = []
    start = perf_counter()
    checkpoint = folder / "best.pt"
    for epoch in range(1, epochs + 1):
        model.train()
        error = 0.0
        updates = 0
        tick = perf_counter()
        wait = compute = 0.0
        last = tick
        for images, targets, _ in batches:
            ready = perf_counter()
            wait += ready - last
            targets = targets.float().cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                pred = model(images.cuda()).flatten()
                loss = loss_fn(pred, (targets - mean) / sd)
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            updates += int(scaler.get_scale() >= scale)
            error += (pred.detach().float() * sd + mean - targets).abs().sum().item()
            last = perf_counter()
            compute += last - ready
        if updates:
            scheduler.step()
        train_mae = error / len(train)
        val_mae = mae(predict(model, held, mean, sd, amp))
        if not np.isfinite([train_mae, val_mae]).all():
            raise ValueError("Nonfinite epoch error")
        improved = val_mae < best
        if improved:
            best, best_epoch = val_mae, epoch
        if improved and not search:
            torch.save(
                {
                    "model": model.state_dict(),
                    "mean": mean,
                    "sd": sd,
                    "epoch": epoch,
                    "fold": k,
                },
                checkpoint,
            )
        elapsed = perf_counter() - start
        history.append(
            {
                "epoch": epoch,
                "updates": updates,
                "train_mae": train_mae,
                "val_mae": val_mae,
                "seconds": perf_counter() - tick,
                "train_wait_s": wait,
                "train_compute_s": compute,
            }
        )
        pd.DataFrame(history).to_csv(folder / "epochs.csv", index=False)
        line = (
            f"{folder.parent.name} fold {k + 1}/5 epoch {epoch}/{epochs} train MAE {train_mae:.2f} val MAE {val_mae:.2f} "
            f"elapsed {elapsed:.1f}s fold ETA {elapsed / epoch * (epochs - epoch):.1f}s"
        )
        print(line, flush=True)
        print(line, file=log, flush=True)
        if epoch - best_epoch >= cfg["patience"]:
            break
    if search:
        return {"val_mae": best, "best_epoch": best_epoch, "timing": history[-1]}
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    )
    predictions = predict(model, held, mean, sd, amp)
    if not np.isclose(mae(predictions), best, atol=1e-4):
        raise ValueError("Restored checkpoint mismatch")
    predictions.assign(fold=k).to_csv(folder / "predictions.csv", index=False)
    clean = (
        batches.dataset
        if frozen
        else LordosisDataset(
            train, role="train", fold=k, size=cfg["size"], augment="none"
        )
    )
    clean_train = predict(
        model, DataLoader(clean, batch_size=cfg["batch_size"]), mean, sd, amp
    )
    clean_train.to_csv(folder / "train.csv", index=False)
    return {
        **(
            {"peak_mib": torch.cuda.max_memory_allocated() / 2**20}
            if cfg["model"].startswith("dino_")
            else {}
        ),
        "seed": seed,
        "mean": mean,
        "sd": sd,
        "best_epoch": best_epoch,
        "train_mae": mae(clean_train),
        "val_mae": best,
    }
