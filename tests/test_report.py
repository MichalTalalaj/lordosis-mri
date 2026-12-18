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
        counts = report.build(out)
        slides = out / "figures/slides"
        assert counts["figures"] == 8
        assert {p.stem for p in slides.glob("*.png")} == {
            p.stem for p in slides.glob("*.pdf")
        }
        assert len(list(slides.glob("*.png"))) == counts["figures"]
        assert len(list((out / "figures/mri").glob("*.png"))) > 0
        assert {p.stem for p in (out / "tables").glob("*.csv")} == {
            p.stem for p in (out / "tables").glob("*.md")
        }
        key = out / "KEY_NUMBERS.md"
        report.write(
            key, report.read(key).replace("Mean baseline | ", "Mean baseline | 99", 1)
        )
        with pytest.raises(ValueError, match="Test metric"):
            report.verify(out, 42)
        checklist = out / "TRIPOD_AI_CHECKLIST.md"
        report.write(checklist, report.read(checklist).replace("27c|", "27b|"))
        with pytest.raises(ValueError, match="TRIPOD"):
            report.verify(out, 42)


def test_overlapping_slide_labels() -> None:
    fig = report.plotting.Figure()
    fig.text(0.5, 0.5, "First", fontsize=16)
    fig.text(0.5, 0.5, "Second", fontsize=16)
    canvas = report.plotting.FigureCanvasAgg(fig)
    with pytest.raises(ValueError, match="Overlapping"):
        report.plotting.check_layout(fig, canvas.get_renderer())


def test_readable_names_preserve_targets() -> None:
    assert (
        report.readable("[dino_ft2](figures/T12_dino_ft2_scatter.png)")
        == "[DINOv2 (fine-tuned, 2 blocks)](figures/T12_dino_ft2_scatter.png)"
    )
