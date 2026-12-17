"""Synthetic checks for sagittal inventory rules."""

from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import pytest

from lordosis.manifest import clean, geometry, group, metadata


def test_metadata() -> None:
    assert clean("study_year", "2016") == clean("study_year", "20160101") == 2016
    assert clean("age", "031Y") == 31
    assert clean("field_strength_T", "10000") is None
    assert clean("field_strength_T", "unknown") is None
    assert clean("manufacturer", "Anonymized") is None


def test_conflicting_headers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    headers = {
        "a": {"PatientAge": "031Y", "PatientSex": "M"},
        "b": {"PatientAge": "032Y", "PatientSex": "F"},
    }
    for name in headers:
        (tmp_path / name).touch()

    def read(path: Path, *, stop_before_pixels: bool, specific_tags: list[str]) -> dict:
        assert stop_before_pixels
        assert set(headers[path.name]).issubset(specific_tags)
        return headers[path.name]

    monkeypatch.setattr(pydicom, "dcmread", read)
    removed = Counter()
    result = metadata(tmp_path, "P001", removed, defaultdict(lambda: defaultdict(set)))
    assert result["age"] is None and result["sex"] is None
    assert removed == {"age": 1, "sex": 1}


def test_transitive_grouping() -> None:
    rows = [{"alias": a} for a in "ABCDE"]
    group(
        rows,
        {
            "PatientID": {"known": set("AB"), "Anonymized": set("DE")},
            "StudyInstanceUID": {"study": set("BC")},
            "image_hash": {"hash": set("CD")},
        },
    )
    assert [r["subject_group"] for r in rows] == list("AAAAE")


def test_hash_includes_affine_and_voxels(tmp_path: Path) -> None:
    path = tmp_path / "image.nii.gz"
    data = np.ones((3, 4, 5), dtype=np.int16)
    affine = np.eye(4)

    def digest() -> str:
        nib.save(nib.Nifti1Image(data, affine), path)
        return geometry(path)["image_hash"]

    original = digest()
    assert digest() == original
    affine[0, 3] = 1
    assert digest() != original
    affine[0, 3] = 0
    data[0, 0, 0] = 0
    assert digest() != original
