"""Exercise clean assembly and detect drift without running any models."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from lordosis import report


@pytest.mark.skipif(
    not report.METRICS.exists(), reason="Local evaluation exports required"
)
def test_clean_package() -> None:
    with TemporaryDirectory(dir="runs") as folder:
        out = Path(folder) / "final"
        report.build(out)
        assert len(list((out / "figures/mri").glob("*.png"))) > 0
        assert {p.stem for p in (out / "tables").glob("*.csv")} == {
            p.stem for p in (out / "tables").glob("*.md")
        }
        key = out / "KEY_NUMBERS.md"
        report.write(
            key, report.read(key).replace("train_mean | ", "train_mean | 99", 1)
        )
        with pytest.raises(ValueError, match="Test metric"):
            report.verify(out, 42)
        checklist = out / "TRIPOD_AI_CHECKLIST.md"
        report.write(checklist, report.read(checklist).replace("27c|", "27b|"))
        with pytest.raises(ValueError, match="TRIPOD"):
            report.verify(out, 42)
