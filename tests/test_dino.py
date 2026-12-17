"""Verify token order, head dimensions and cache isolation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from lordosis import dino


def test_finetune_optimizer(monkeypatch) -> None:
    """Only the final two blocks, output norm and head may update."""
    import yaml
    from torch import nn

    from lordosis.config import PROJECT_ROOT
    from lordosis.train import build_model

    backbone = nn.Module()
    backbone.embeddings = nn.Linear(2, 2)
    backbone.encoder = nn.Module()
    backbone.encoder.layer = nn.ModuleList(nn.Linear(2, 2) for _ in range(12))
    backbone.layernorm = nn.LayerNorm(2)
    monkeypatch.setattr(dino, "pretrained", lambda cfg: backbone)
    monkeypatch.setattr(nn.Module, "cuda", lambda self: self)
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/dino_ft2.yaml").read_text())
    model, opt = build_model(cfg)
    body, head = opt.param_groups
    assert (body["lr"], head["lr"]) == (1e-5, 1e-3)
    expected = set(backbone.encoder.layer[10:].parameters()) | set(
        backbone.layernorm.parameters()
    )
    assert set(body["params"]) == expected
    assert set(head["params"]) == set(model.fc.parameters())
    assert {p for p in model.parameters() if p.requires_grad} == expected | set(
        model.fc.parameters()
    )


def test_grid_and_head() -> None:
    def fake(pixel_values):
        tokens = torch.arange(1370.0).view(1, -1, 1).expand(1, -1, 768)
        return SimpleNamespace(last_hidden_state=tokens)

    with pytest.raises(ValueError):
        dino.patches(fake, torch.zeros(1, 3, 224, 224))
    grid = dino.patches(fake, torch.zeros(1, 3, 518, 518))
    assert grid.shape == (1, 768, 37, 37)
    assert grid[0, 0, 0, 0] == 1 and grid[0, 767, 1, 0] == 38
    assert grid[0, 0, -1, -1] == 1369
    model = dino.head(0.5).eval()
    with torch.no_grad():
        mid = model[:6](grid)
        assert mid.shape == (1, 128, 19, 19)
        assert model[6:](mid).shape == (1, 1)


def test_cache_inputs(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dino, "SLICES", tmp_path)
    monkeypatch.setattr(dino, "CACHE", tmp_path)
    cfg = {"size": 518, "augment": "none", "revision": "a"}
    rows = pd.DataFrame({"alias": ["P001"], "split": ["train"], "LL": [10.0]})
    with pytest.raises(ValueError):
        dino.prepare(rows.assign(split="test"), cfg)
    with pytest.raises(ValueError):
        dino.prepare(rows, dict(cfg, augment="light"))
    source = tmp_path / "P001.npy"
    np.save(source, [1])
    path = dino.feature_path("P001", cfg)
    path.parent.mkdir(parents=True)
    np.save(path, np.zeros(dino.SHAPE, dtype=np.float32))
    assert dino.samples(rows, cfg)[0][1:] == (10.0, "P001")
    assert dino.samples(rows.assign(LL=20.0), cfg)[0][1:] == (20.0, "P001")
    assert dino.feature_path("P001", dict(cfg, revision="b")) != path
    np.save(source, [2])
    assert dino.feature_path("P001", cfg) != path
    np.save(path, [0])
    with pytest.raises(ValueError):
        dino.load_feature(path)
