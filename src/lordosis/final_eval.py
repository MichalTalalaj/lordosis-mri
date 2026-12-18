"""Evaluate the frozen tuning refits without fitting any parameters."""

import json
import random
from importlib.metadata import version
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from lordosis import dino, evaluate
from lordosis.config import PROJECT_ROOT
from lordosis.data import model_input
from lordosis.metrics import SEED
from lordosis.preprocess import preprocess
from lordosis.preprocess_audit import development
from lordosis.splits import CACHE, FROZEN
from lordosis.train import build_model, predict, target_scale

MODELS = ("resnet18", "dino_frozen", "dino_ft2")
ROOT = evaluate.RUNS / "T12"


def refit(model: str) -> Path:
    return evaluate.RUNS / "optuna" / model / "oof"


def checkpoint(cfg: dict, k: int, dev: pd.DataFrame) -> dict:
    """Check training membership and the inverse target transform before inference."""
    folder = refit(cfg["model"]) / f"fold{k}"
    train = dev[dev.fold != str(k)]
    actual = pd.read_csv(folder / "train.csv")
    if sorted(actual.alias) != sorted(train.alias):
        raise ValueError("Unexpected checkpoint training aliases")
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if state["fold"] != k or not np.allclose(
        [state["mean"], state["sd"]], target_scale(train), rtol=0, atol=1e-10
    ):
        raise ValueError("Incorrect checkpoint fold or target scaling")
    return state


@torch.no_grad()
def inputs(rows: pd.DataFrame, cfg: dict) -> DataLoader:
    """Reproduce development preprocessing and frozen feature extraction in memory."""
    frozen = cfg["model"] == "dino_frozen"
    if frozen:
        backbone = dino.pretrained(cfg).eval().cuda()
    samples = []
    for row in rows.itertuples():
        image = nib.load(row.image_path)
        spacing = tuple(map(float, image.header.get_zooms()[:2]))
        plane = np.asarray(image.dataobj[:, :, int(row.slice_idx)])
        x = model_input(preprocess(plane, spacing), cfg["size"])
        if frozen:
            states = backbone(
                pixel_values=x[None].cuda(), output_hidden_states=True
            ).hidden_states
            x = dino.layer_grid(states, cfg["layer"], backbone.layernorm)[0].cpu()
        samples.append((x, float(row.LL), row.alias))
    return DataLoader(
        samples, batch_size=cfg["batch_size"], num_workers=cfg["num_workers"]
    )


def ensemble(
    dev: pd.DataFrame, rows: pd.DataFrame, cfg: dict, folds: range
) -> pd.DataFrame:
    """Average fold predictions only after conversion to degrees."""
    torch.set_num_threads(cfg.get("threads", 1))
    loader = inputs(rows, cfg)
    model, _ = build_model(cfg)
    result = pd.DataFrame(index=rows.alias)
    for k in folds:
        state = checkpoint(cfg, k, dev)
        model.load_state_dict(state["model"])
        frame = predict(model, loader, state["mean"], state["sd"], cfg["amp"])
        if list(frame.alias) != list(rows.alias):
            raise ValueError("Incomplete inference")
        result[f"fold{k}"] = frame.pred.to_numpy()
    result["pred"] = result.mean(axis=1, skipna=False)
    return result.reset_index()


def run(*, final: bool, force: bool, reason: str) -> None:
    """Preflight every selected checkpoint before reserving any test use."""
    from lordosis.final_metrics import summarize

    dev = development()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    folds = range(5 if final else 1)
    configs = {"train_mean": {"model": "train_mean", "seed": SEED}}
    for name in MODELS:
        cfg = yaml.safe_load((PROJECT_ROOT / f"configs/final/{name}.yaml").read_text())
        folder = refit(name)
        if (
            not (folder / "DONE").exists()
            or cfg != json.loads((folder / "run.json").read_text())["config"]
            or cfg["model"] != name
        ):
            raise ValueError("Tuned configuration mismatch")
        configs[name] = cfg
        for k in folds:
            checkpoint(cfg, k, dev)

    root = ROOT if final else ROOT.with_name("T12_smoke")
    splits = pd.read_csv(FROZEN, dtype=str)
    if final:
        if evaluate.LOG.exists() and evaluate.LOG.stat().st_size and not force:
            raise PermissionError("Existing test use. Repeat requires --force --reason")
        for name, cfg in configs.items():
            evaluate.record_test_use(name, cfg, final=final, force=force, reason=reason)
        selected = splits[splits.split == "test"]
    else:
        selected = splits[splits.fold == "0"].head(8)
    aliases = pd.read_csv(CACHE / "dataset_final.csv", usecols=["alias"])
    rows = pd.read_csv(
        CACHE / "dataset_final.csv",
        usecols=[
            "alias",
            "subject_group",
            "LL",
            "image_path",
            "slice_idx",
            "age",
            "sex",
            "model",
        ],
        skiprows=[
            i for i, a in enumerate(aliases.alias, 1) if a not in set(selected.alias)
        ],
    )
    rows = selected.merge(rows, on=["alias", "subject_group"], validate="one_to_one")
    if len(rows) != len(selected) or not np.isfinite(rows.LL).all():
        raise ValueError("Incomplete evaluation data")
    root.mkdir(exist_ok=True)
    (root / "DONE").unlink(missing_ok=True)
    metadata = {
        "config": configs,
        "seed": SEED,
        "git_commit": evaluate.commit(),
        "final": final,
        "versions": {
            p: version(p)
            for p in (
                "torch",
                "torchvision",
                "transformers",
                "numpy",
                "pandas",
                "nibabel",
                "scipy",
                "matplotlib",
            )
        },
    }
    (root / "run.json").write_text(json.dumps(metadata, indent=2))
    table = rows[["alias", "subject_group", "age", "sex", "model", "LL"]].rename(
        columns={"model": "scanner", "LL": "ref"}
    )
    table.to_csv(root / "cohort.csv", index=False)
    for name, cfg in configs.items():
        folder = root / name
        folder.mkdir(exist_ok=True)
        if name == "train_mean":
            training = dev if final else dev[dev.fold != "0"]
            pred = pd.DataFrame({"alias": rows.alias, "pred": training.LL.mean()})
        else:
            pred = ensemble(dev, rows, cfg, folds)
            if not final:
                saved = pd.read_csv(refit(name) / "fold0/predictions.csv").set_index(
                    "alias"
                )
                error = abs(
                    pred.pred.to_numpy() - saved.loc[pred.alias, "pred"].to_numpy()
                ).max()
                print(name, "max OOF difference", error, flush=True)
                np.testing.assert_allclose(error, 0, atol=1e-4)
        table[["alias", "subject_group", "ref"]].merge(
            pred, on="alias", validate="one_to_one"
        ).to_csv(folder / "predictions.csv", index=False)
    summarize(root, selected, configs, final)
    (root / "DONE").touch()
