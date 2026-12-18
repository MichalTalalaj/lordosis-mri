import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from lordosis.explain import bands, gradcam, mass, region
from lordosis.preprocess import STEP


def test_rank_by_absolute_error():
    table = pd.DataFrame({"alias": np.arange(23), "pred": -np.arange(23), "ref": 0})
    assert bands(table.iloc[::-1]) == {
        "lowest": [0, 1, 2, 3],
        "median": [9, 10, 11, 12],
        "highest": [19, 20, 21, 22],
    }


def test_gradcam_degree_scale_and_sign():
    model = nn.Sequential(
        nn.Identity(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2, 1, bias=False),
    )
    model[-1].weight.data.copy_(torch.tensor([[1.0, -1.0]]))
    x = torch.tensor([[[[2.0, 1.0]], [[1.0, 3.0]]]])
    torch.testing.assert_close(
        gradcam(model, model[0], x, 4.0), torch.tensor([[[2.0, 0.0]]])
    )
    assert model[-1].weight.grad is None and not model[0]._forward_hooks


def test_physical_dilation_and_axes():
    bones = np.zeros((501, 301), bool)
    bones[290, 130] = True
    roi = region(bones, (0.5, 1.0))
    y, x = np.nonzero(roi)
    np.testing.assert_allclose(
        ([x.mean(), y.mean()] - np.array(roi.shape) / 2) * STEP, [20, -20], atol=1
    )
    np.testing.assert_allclose([np.ptp(x) * STEP, np.ptp(y) * STEP], [10, 10], atol=1.5)


def test_mass():
    roi = np.array([[[True, False], [False, False]]])
    np.testing.assert_allclose(mass(np.ones_like(roi), roi), [0.25])
    np.testing.assert_allclose(mass(roi, roi), [1])
    for val in (0, -1, np.nan):
        with pytest.raises(ValueError):
            mass(np.full(roi.shape, val), roi)
