"""Synthetic checks for sagittal inventory rules."""

from pathlib import Path

import nibabel as nib
import numpy as np

from lordosis.manifest import clean, geometry, group


def test_metadata() -> None:
    assert clean("study_year", "2016") == clean("study_year", "20160101") == 2016
    assert clean("age", "031Y") == 31
    assert clean("field_strength_T", "10000") is None
    assert clean("manufacturer", "Anonymized") is None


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
