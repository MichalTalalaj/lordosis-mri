"""Generate explanation maps only. No scoring of predictions or model updates."""

import argparse
import hashlib
import json
import random
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.ndimage import distance_transform_edt
from torch import nn
from torch.nn.functional import interpolate

from lordosis import dino, evaluate, labels
from lordosis import final_eval as final
from lordosis.data import model_input
from lordosis.metrics import CONFIDENCE, RESAMPLES, SEED
from lordosis.preprocess import preprocess, resample
from lordosis.preprocess_audit import development
from lordosis.splits import CACHE, FROZEN
from lordosis.train import build_model

OUT = evaluate.RUNS / "T13"
LOG = evaluate.RUNS / "TEST_EXPLAIN.jsonl"
RADIUS = 5
BANDS = ("lowest", "median", "highest")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot(configs: dict, folds: range, smoke: bool) -> dict:
    """Fingerprint weights and all protected evaluation outputs."""
    paths = [final.refit(m) / f"fold{k}/best.pt" for m in final.MODELS for k in folds]
    revision = configs["dino_frozen"]["revision"]
    paths.append(
        CACHE
        / "hf/hub/models--facebook--dinov2-base/snapshots"
        / revision
        / "model.safetensors"
    )
    if not smoke:
        paths.extend([evaluate.LOG, *final.ROOT.rglob("*")])
    return {
        p.relative_to(evaluate.PROJECT_ROOT).as_posix(): digest(p)
        for p in paths
        if p.is_file()
    }


def bands(table: pd.DataFrame) -> dict:
    """Select consecutive central ranks, breaking symmetric ties toward lower ranks."""
    order = table.assign(error=(table.pred - table.ref).abs()).sort_values(
        ["error", "alias"]
    )
    start = (len(order) - 4) // 2
    return dict(
        zip(
            BANDS,
            [
                part.alias.tolist()
                for part in (order[:4], order.iloc[start : start + 4], order[-4:])
            ],
            strict=True,
        )
    )


def region(bones: np.ndarray, spacing: tuple) -> np.ndarray:
    """Dilate on the native physical grid before mapping into the input frame."""
    return resample(
        distance_transform_edt(~bones, sampling=spacing) <= RADIUS, spacing, mask=True
    ).astype(bool)


def slices(rows: pd.DataFrame) -> tuple:
    cfg = yaml.safe_load(labels.CONFIG.read_text(encoding="utf-8"))
    images, regions = [], []
    for row in rows.itertuples():
        image, mask = nib.load(row.image_path), nib.load(row.mask_path)
        np.testing.assert_allclose(image.affine, mask.affine, atol=1e-4)
        spacing = tuple(map(float, image.header.get_zooms()[:2]))
        i = int(row.slice_idx)
        images.append(preprocess(np.asarray(image.dataobj[:, :, i]), spacing))
        result = labels.measure(np.asarray(mask.dataobj[:, :, i]), spacing, cfg)
        np.testing.assert_allclose(result.ll, row.LL, atol=1e-6)
        bones = [result.levels[level].pixels for level in ("L1", "S1")]
        if not all(resample(b, spacing, mask=True).any() for b in bones):
            raise ValueError("Missing bone in input frame")
        regions.append(region(bones[0] | bones[1], spacing))
    return np.stack(images), np.stack(regions)


def gradcam(
    model: nn.Module, layer: nn.Module, x: torch.Tensor, sd: float
) -> torch.Tensor:
    """Differentiate the degree output only from the target activation onward."""
    saved = []

    def capture(module: nn.Module, args: tuple, out: torch.Tensor) -> torch.Tensor:
        saved.append(out.detach().requires_grad_())
        return saved[-1]

    hook = layer.register_forward_hook(capture)
    try:
        output = model(x)
    finally:
        hook.remove()
    activation = saved[0]
    grad = torch.autograd.grad(output.sum() * sd, activation)[0]
    return (activation.detach() * grad.mean((2, 3), keepdim=True)).sum(1).relu()


@torch.no_grad()
def features(backbone: nn.Module, x: torch.Tensor, cfg: dict) -> tuple:
    frozen = cfg["model"] == "dino_frozen"
    result = backbone(
        pixel_values=x, output_hidden_states=frozen, output_attentions=True
    )
    attn = result.attentions[-1][:, :, 0, 1:].mean(1).reshape(-1, 37, 37)
    if frozen:
        grid = dino.layer_grid(result.hidden_states, cfg["layer"], backbone.layernorm)
    else:
        grid = result.last_hidden_state[:, 1:].transpose(1, 2).reshape(-1, *dino.SHAPE)
    return grid, attn


def ensemble(images: np.ndarray, dev: pd.DataFrame, cfg: dict, folds: range) -> dict:
    name = cfg["model"]
    model, _ = build_model(cfg)
    model.eval().requires_grad_(False)
    backbone = None
    if name != "resnet18":
        backbone = (
            model.backbone
            if name == "dino_ft2"
            else dino.pretrained(cfg).eval().cuda().requires_grad_(False)
        )
        backbone.set_attn_implementation("eager")
    inputs = [model_input(image, cfg["size"])[None].cuda() for image in images]
    maps = {}
    for k in folds:
        state = final.checkpoint(cfg, k, dev)
        model.load_state_dict(state["model"])
        cams, attention = [], []
        for x in inputs:
            if backbone is None:
                cam = gradcam(model, model.layer4, x, state["sd"])
            else:
                grid, attn = features(backbone, x, cfg)
                attention.append(attn)
                head = model.fc if name == "dino_ft2" else model
                cam = gradcam(head, head[0], grid, state["sd"])
            cams.append(cam)
        for key, batch in (("Grad-CAM", cams), ("Attention", attention)):
            if batch:
                maps[key] = maps.get(key, 0) + torch.cat(batch) / len(folds)
        print(f"{name} fold {k + 1}/{len(folds)} complete", flush=True)
    return {
        key: interpolate(
            value[:, None], size=images.shape[1:], mode="bilinear", align_corners=False
        )[:, 0]
        .cpu()
        .numpy()
        for key, value in maps.items()
    }


def mass(maps: np.ndarray, regions: np.ndarray) -> np.ndarray:
    total = maps.sum((1, 2), dtype=float)
    if not np.isfinite(total).all() or (maps < 0).any() or (total <= 0).any():
        raise ValueError("Invalid or empty ensemble saliency")
    return (maps * regions).sum((1, 2), dtype=float) / total


def log_event(meta: dict, event: str, hashes: dict) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "event": event,
                    "git_commit": meta["git_commit"],
                    "aliases": meta["aliases"],
                    "models": list(final.MODELS),
                    "hashes": hashes,
                }
            )
            + "\n"
        )


def test_rows(selected: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Read saved errors only for illustration rank. Require exact cohort coverage."""
    path = CACHE / "dataset_final.csv"
    aliases = pd.read_csv(path, usecols=["alias"]).alias
    keep = set(selected.alias)
    data = pd.read_csv(
        path,
        usecols=[
            "alias",
            "subject_group",
            "image_path",
            "mask_path",
            "slice_idx",
            "LL",
        ],
        skiprows=[i for i, a in enumerate(aliases, 1) if a not in keep],
    )
    rows = selected.merge(data, on=["alias", "subject_group"], validate="one_to_one")
    if len(rows) != len(selected):
        raise ValueError("Missing test cases")
    for name in final.MODELS:
        table = pd.read_csv(final.ROOT / name / "predictions.csv")
        if sorted(table.alias) != sorted(keep) or not np.isfinite(table.pred).all():
            raise ValueError("Invalid prediction coverage")
        ordered = table.set_index("alias").loc[rows.alias]
        np.testing.assert_array_equal(ordered.subject_group, rows.subject_group)
        np.testing.assert_allclose(ordered.ref, rows.LL)
        meta["panels"][name] = bands(table)
    return rows


def run(smoke: bool) -> None:
    dev = development()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    root = OUT.with_name("T13_smoke") if smoke else OUT
    root.mkdir(exist_ok=True)
    if not smoke and (root / "DONE").exists():
        raise PermissionError("Explanations complete. Use lordosis.explain_report")
    folds = range(1 if smoke else 5)
    configs = {
        m: yaml.safe_load(
            (evaluate.PROJECT_ROOT / f"configs/final/{m}.yaml").read_text()
        )
        for m in final.MODELS
    }
    split = pd.read_csv(FROZEN, dtype=str)
    selected = dev[dev.fold == "0"].head(3) if smoke else split[split.split == "test"]
    if not smoke:
        saved = json.loads((final.ROOT / "run.json").read_text())
        entries = [json.loads(line) for line in evaluate.LOG.read_text().splitlines()]
        if (
            not (final.ROOT / "DONE").exists()
            or not saved["final"]
            or sorted(e["model"] for e in entries) != sorted(saved["config"])
        ):
            raise ValueError("Incomplete final evaluation")
        for entry in entries:
            name = entry["model"]
            cfg = saved["config"][name]
            if (
                entry["force"]
                or entry["git_commit"] != saved["git_commit"]
                or entry["config_hash"]
                != hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
                or (name != "train_mean" and configs[name] != cfg)
            ):
                raise ValueError("Final config or lock mismatch")
    for m, cfg in configs.items():
        folder = final.refit(m)
        if (
            cfg["model"] != m
            or json.loads((folder / "run.json").read_text())["config"] != cfg
            or not (folder / "DONE").exists()
        ):
            raise ValueError("Refit mismatch")
        for k in folds:
            if (
                not smoke
                and (folder / f"fold{k}/best.pt").stat().st_mtime
                > datetime.fromisoformat(entries[0]["timestamp"]).timestamp()
            ):
                raise ValueError("Checkpoint modified after test access")
            final.checkpoint(cfg, k, dev)
    (root / "DONE").unlink(missing_ok=True)
    before = snapshot(configs, folds, smoke)
    meta = {
        "config": configs,
        "seed": SEED,
        "git_commit": evaluate.commit(),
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
        "before": before,
        "aliases": selected.alias.tolist(),
        "panels": {},
        "radius": RADIUS,
        "folds": len(folds),
        "confidence": CONFIDENCE,
        "resamples": RESAMPLES,
    }
    if not smoke:
        log_event(meta, "start", before)
    try:
        rows = selected if smoke else test_rows(selected, meta)
        images, regions = slices(rows)
        arrays = {"images": images, "regions": regions}
        scores = rows[["alias", "subject_group"]].copy()
        scores["area"] = regions.mean((1, 2))
        for name, cfg in configs.items():
            for method, maps in ensemble(images, dev, cfg, folds).items():
                key = f"{name} {method}"
                scores[key] = mass(maps, regions)
                arrays[key] = maps
        scores.to_csv(root / "scores.csv", index=False)
        np.savez(root / "maps.npz", **arrays)
    finally:
        after = snapshot(configs, folds, smoke)
        if not smoke:
            log_event(meta, "end", after)
        if before != after:
            raise ValueError("Protected files changed")
    meta["after"] = after
    (root / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    (root / "DONE").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--explain", action="store_true")
    run(parser.parse_args().smoke)
