"""Shared figure style, ground-truth figures and private QC overlays."""

import os
from pathlib import Path
from textwrap import fill

from lordosis.config import PROJECT_ROOT

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "runs/mpl"))

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from skimage.measure import find_contours

from lordosis.geometry import Spacing, pixels_to_mm
from lordosis.labels import Measurement, measure
from lordosis.metrics import metrics

FINAL = PROJECT_ROOT / "reports/final"
FIGURES = FINAL / "figures"
STYLE = {
    "font.size": 12,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 200,
}
COLORS = ("#56B4E9", "#E69F00", "#009E73")


@mpl.rc_context(STYLE)
def explanation_panel(
    name: str,
    model: str,
    band: str,
    aliases: list[str],
    images: np.ndarray,
    regions: np.ndarray,
    maps: dict[str, np.ndarray],
) -> None:
    """Keep overlays and anatomical outlines in the private figure folder."""
    (FIGURES / "mri").mkdir(parents=True, exist_ok=True)
    rows = len(maps) + 1
    fig = Figure(figsize=(12, 3 * rows + 0.9), layout="constrained")
    axes = fig.subplots(rows, len(aliases))
    fig.suptitle(
        f"{model}   |   {band.capitalize()} absolute error",
        color=MODEL_COLORS[model],
        weight="bold",
    )
    for j, alias in enumerate(aliases):
        axes[0, j].set_title(alias)
        for i, (label, values) in enumerate({"MRI": None, **maps}.items()):
            ax = axes[i, j]
            ax.imshow(images[j].astype(float), cmap="gray", vmin=0, vmax=1)
            if values is not None:
                heat = values[j] / values[j].max()
                ax.imshow(
                    heat, cmap="inferno", vmin=0, vmax=1, alpha=np.sqrt(heat) * 0.87
                )
            ax.contour(regions[j], levels=[0.5], colors=["#65efff"], linewidths=0.8)
            ax.set(xticks=[], yticks=[])
            if j == 0:
                ax.set_ylabel(label, weight="bold")
    fig.supxlabel(
        "Cyan outlines mark the scoring regions. Brighter colours show more saliency relative to each map’s peak.",
        fontsize=11,
    )
    publish(
        fig,
        name,
        f"{model}, {band} absolute error. MRI and fold-averaged maps with scoring regions. Private interpretability slide.",
    )


def augmentation_grid(samples: dict[str, np.ndarray]) -> None:
    """Display augmented development slices before channel normalisation."""
    (FIGURES / "mri").mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        fig = Figure(figsize=(11, 12), layout="constrained")
        for ax, (alias, image) in zip(
            fig.subplots(4, 4).flat, samples.items(), strict=True
        ):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set_title(alias)
            ax.set_axis_off()
        publish(
            fig,
            "mri/T06_augmentation",
            "Light augmentation on training slices before ImageNet normalisation. Private slide material.",
        )


def overlay(
    ax: mpl.axes.Axes, result: Measurement, length: float, private: bool
) -> None:
    """Label traced levels and extend the fitted lines in physical coordinates."""
    for name, part in result.levels.items():
        ax.text(
            *part.center,
            name,
            ha="center",
            va="center",
            color="white",
            weight="bold",
            fontsize=9 if private else 11,
            bbox={
                "boxstyle": "round,pad=0.15",
                "fc": "#12263A",
                "ec": "none",
                "alpha": 0.85,
            },
        )
    for name, line in result.lines.items():
        points = line.center_mm + np.array([[-length], [length]]) * line.direction
        ax.plot(
            *points.T,
            color=("#FFEE55" if name == "L1" else "#FF80C0")
            if private
            else ("#00649A" if name == "L1" else "#AE3374"),
            lw=2,
        )


def save_qc(
    path: Path,
    image: np.ndarray,
    mask: np.ndarray,
    spacing: Spacing,
    result: Measurement,
    row: dict,
) -> None:
    """Save a private full-field overlay with an alias and exclusion reasons."""
    with mpl.rc_context(STYLE):
        fig = Figure(figsize=(6, 6.8))
        ax = fig.add_axes((0.01, 0.01, 0.98, 0.86))
        ap, si = spacing
        w, h = np.array(mask.shape) * spacing
        ax.imshow(
            image.T,
            cmap="gray",
            extent=(-ap / 2, w - ap / 2, h - si / 2, -si / 2),
            origin="upper",
            interpolation="bilinear",
        )
        for value, color in enumerate(COLORS, 1):
            for curve in find_contours(mask == value, 0.5, fully_connected="high"):
                ax.plot(*pixels_to_mm(curve, spacing).T, color=color, lw=0.65)
        overlay(ax, result, 0.28 * w, True)
        ax.set(xlim=(0, w), ylim=(h, 0))
        ax.set_axis_off()
        ll = f"{result.ll:.1f}°" if np.isfinite(result.ll) else "unavailable"
        fig.suptitle(
            f"{row['alias']}    Slice {row['slice_idx']}    LL {ll}",
            weight="bold",
            y=0.99,
        )
        fig.text(
            0.5,
            0.925,
            fill(row["flags"].replace("|", ", ") or "Included", 60),
            ha="center",
            color="#006B50" if row["included"] else "#AA3322",
            fontsize=10,
        )
        fig.savefig(path)


def contact_sheet(folder: Path, rows: list[dict]) -> None:
    """Write a standalone local gallery, keeping missing angles last on LL sort."""
    cards = []
    for row in sorted(rows, key=lambda r: (r["included"], r["alias"])):
        alias = row["alias"]
        angle = f"{row['LL']:.1f}°" if np.isfinite(row["LL"]) else "unavailable"
        cards.append(f"""<a href="{alias}.png" data-ll="{row["LL"]}" data-ok="{int(row["included"])}">
        <img loading="lazy" src="{alias}.png" alt="{alias} slice overlay">
        <b>{alias} · LL {angle}</b><br>{row["flags"].replace("|", ", ") or "Included"}</a>""")
    html = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><title>Lumbar angle QC</title>
<style>body{font:16px system-ui;margin:2%;color:#12263a}main{display:grid;gap:1em;
grid-template-columns:repeat(auto-fit,minmax(250px,1fr))}a{padding:.5em;border:2px solid #009e73;
color:inherit;text-decoration:none}a[data-ok="0"]{border-color:#aa3322}img{width:100%}
select{font:inherit}</style><h1>Lumbar angle QC</h1>
<p>Blue bone · orange disc · green canal · yellow L1 line · pink S1 line. Open a thumbnail for full size.</p>
<p><label>Sort by <select id="sort"><option value="flag">Flagged first</option>
<option value="asc">LL low to high</option><option value="desc">LL high to low</option></select></label></p>
<main>"""
        + "\n".join(cards)
        + """</main><script>
const grid=document.querySelector('main'), order=document.querySelector('select');
const cards=Array.from(grid.children);
order.onchange=()=>grid.append(...cards.slice().sort((a,b)=>{
 if(order.value==='flag')return a.dataset.ok-b.dataset.ok;
 const x=Number(a.dataset.ll), y=Number(b.dataset.ll);
 return Number(isNaN(x))-Number(isNaN(y)) || (order.value==='asc'?x-y:y-x);
}));
</script></html>"""
    )
    (folder / "index.html").write_text(html, encoding="utf-8")


def publish(fig: Figure, name: str, caption: str) -> None:
    """Export both slide formats and update the figure catalogue by filename."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        # Avoid timestamp-only changes when regenerating identical figures.
        metadata = {"CreationDate": None} if fmt == "pdf" else None
        fig.savefig(
            FIGURES / f"{name}.{fmt}", bbox_inches="tight", dpi=200, metadata=metadata
        )
    index = FINAL / "FIGURES.md"
    lines = (
        index.read_text(encoding="utf-8").splitlines()
        if index.exists()
        else ["# Figures", ""]
    )
    entry = f"- [{name}](figures/{name}.png) · [PDF](figures/{name}.pdf) — {caption}"
    lines = [line for line in lines if not line.startswith(f"- [{name}]")]
    index.write_text("\n".join([*lines, entry]) + "\n", encoding="utf-8")


def schematic_mask() -> np.ndarray:
    """Create an artificial stack with a progressively steeper lower endplate."""
    x, y = np.indices((240, 460)) * 0.5
    mask = np.zeros(x.shape, np.uint8)
    bottom = None
    offset = x - 60
    width = abs(offset) <= 16
    for i, angle in enumerate((-5, -5, 0, 3, 7, 15, 35)):
        top = 10 + 29 * i - offset * np.tan(np.deg2rad(angle))
        depth = y - top
        mask[width & (depth >= 0) & (depth < (24 if i == 6 else 18))] = 1
        if bottom is not None:
            mask[width & (y >= bottom) & (depth < 0)] = 2
        bottom = top + 18
    return mask


def ground_truth_figures(angles: np.ndarray, cfg: dict) -> None:
    """Plot only synthetic pixels and the aggregate distribution."""
    with mpl.rc_context(STYLE):
        mask = schematic_mask()
        result = measure(mask, (0.5, 0.5), cfg)
        if result.failure:
            raise ValueError("Synthetic chain incomplete")
        fig = Figure(figsize=(5, 7), layout="constrained")
        ax = fig.subplots()
        ax.imshow(
            mask.T,
            extent=(
                -0.25,
                mask.shape[0] * 0.5 - 0.25,
                mask.shape[1] * 0.5 - 0.25,
                -0.25,
            ),
            interpolation="nearest",
            cmap=mpl.colors.ListedColormap(["white", "#B9DEEF", "#F2BB54"]),
        )
        overlay(ax, result, 49, False)
        ax.set(
            xlabel="Anterior to posterior (mm)",
            ylabel="Superior to inferior (mm)",
            title=f"Synthetic mask · LL {result.ll:.1f}°",
        )
        for level, color in (("L1", "#00649A"), ("S1", "#AE3374")):
            line = result.lines[level]
            ax.text(
                4,
                line.center_mm[1] - 10,
                f"{line.tilt_deg:+.1f}°",
                color=color,
                weight="bold",
            )
        publish(
            fig,
            "T03_schematic",
            "Synthetic bone and disc mask with the two fitted upper edges. Use on the measurement slide.",
        )
        fig = Figure(figsize=(7, 4.4), layout="constrained")
        ax = fig.subplots()
        ax.hist(angles, bins="auto", color="#0072B2", edgecolor="white")
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        ax.set(
            xlabel="Lumbar lordosis (degrees)",
            ylabel="Volumes",
            title="Included reference angles",
        )
        publish(
            fig,
            "T03_distribution",
            "Distribution of automatic angles after geometry checks. Use on the dataset slide.",
        )


def flow_diagram(
    flow: list[tuple[str, int, str]],
    folds: dict[str, int],
    n_dev: int,
    n_test: int,
    name: str = "T05_flow",
) -> None:
    """Draw sequential exclusions and the final allocation from aggregate counts."""
    with mpl.rc_context(STYLE):
        fig = Figure(figsize=(10, 9))
        ax = fig.add_subplot()
        ax.set(xlim=(0, 1), ylim=(-1.8, len(flow)))
        ax.set_axis_off()

        def box(x: float, y: float, label: str) -> None:
            ax.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                weight="bold",
                color="white",
                bbox={"boxstyle": "round,pad=0.5", "fc": "#124667", "ec": "none"},
            )

        for i, (label, n, reason) in enumerate(flow):
            y = len(flow) - 1 - i
            box(0.35, y, f"{label}  ·  {n}")
            if i:
                ax.annotate(
                    "",
                    (0.35, y + 0.22),
                    (0.35, y + 0.78),
                    arrowprops={"arrowstyle": "->"},
                )
                excluded = flow[i - 1][1] - n
                ax.text(
                    0.38,
                    y + 0.5,
                    fill(f"Excluded {excluded} · {reason}", 49),
                    va="center",
                    fontsize=11,
                )
        for x, label, n in [(0.24, "Development", n_dev), (0.72, "Test", n_test)]:
            ax.annotate("", (x, -0.85), (0.35, -0.2), arrowprops={"arrowstyle": "->"})
            box(x, -1.08, f"{label}  ·  {n}")
        ax.text(0.65, -0.35, "Grouped split · no exclusions", ha="center")
        ax.text(
            0.24,
            -1.56,
            "   ".join(f"Fold {k} · {v}" for k, v in folds.items()),
            ha="center",
            fontsize=10,
        )
        publish(
            fig,
            name,
            "Volumes retained at each stage. Geometry exclusions use the first recorded flag per volume.",
        )


def split_figures(
    flow: list[tuple[str, int, str]],
    folds: dict[str, int],
    dev: np.ndarray,
    test: np.ndarray,
) -> None:
    """Draw sequential exclusions and compare angles on a common percentage scale."""
    flow_diagram(flow, folds, len(dev), len(test))
    with mpl.rc_context(STYLE):
        fig = Figure(figsize=(8, 4.6), layout="constrained")
        ax = fig.subplots()
        bins = np.histogram_bin_edges(np.concatenate([dev, test]), bins="auto")
        for angles, label, color, style in [
            (dev, "Development", "#0072B2", "stepfilled"),
            (test, "Test", "#D55E00", "step"),
        ]:
            ax.hist(
                angles,
                bins=bins,
                weights=np.full(len(angles), 100 / len(angles)),
                color=color,
                histtype=style,
                alpha=0.65 if angles is dev else 1,
                lw=2,
                label=f"{label} (n = {len(angles)})",
            )
        ax.set(xlabel="Lumbar lordosis (degrees)", ylabel="Volumes within each set (%)")
        ax.legend(frameon=False)
        publish(
            fig,
            "T05_angles",
            "Reference angles by split, with identical bins and percentages calculated separately for each set.",
        )


MODEL_COLORS = {
    "train_mean": "#595959",
    "resnet18": "#0072B2",
    "dino_frozen": "#D55E00",
    "dino_ft2": "#009E73",
}
REFERENCE = "Reference LL (degrees)"


@mpl.rc_context(STYLE)
def test_mae(scores: dict, confidence: float) -> None:
    """Compare held-out errors with group bootstrap intervals."""
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    for i, (model, stats) in enumerate(scores.items()):
        mae = stats["mae"]
        color = MODEL_COLORS[model]
        ax.hlines(i, *mae["ci"], color=color, linewidth=3)
        ax.plot(mae["value"], i, "o", color=color, markersize=10)
    ax.set_yticks(range(len(scores)), list(scores))
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set(
        xlabel="Mean absolute error (degrees)",
        title=f"Test error with {confidence:.0%} confidence intervals",
    )
    publish(
        fig,
        "T12_mae",
        f"Test MAE with {confidence:.0%} patient-group bootstrap intervals. Lower is better.",
    )


@mpl.rc_context(STYLE)
def tuning_history(histories: dict[str, dict[int, float]]) -> None:
    """Plot completed trials on separate trial scales with shared error limits."""
    fig = Figure(figsize=(12, 4), layout="constrained")
    axes = fig.subplots(1, len(histories), sharey=True)
    for ax, (model, history) in zip(axes, histories.items(), strict=True):
        x, y = zip(*sorted(history.items()), strict=True)
        ax.scatter(x, y, color=MODEL_COLORS[model], alpha=0.7)
        ax.step(x, np.minimum.accumulate(y), where="post", color=MODEL_COLORS[model])
        ax.set(title=model, xlabel="Trial number")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, nbins=5))
    axes[0].set_ylabel("Mean fold MAE (degrees)")
    publish(
        fig,
        "tuning_history",
        "Dots show completed trials. Steps show the lowest validation error so far. Pruned trials are omitted.",
    )


ERROR = "Predicted − reference LL (degrees)"


@mpl.rc_context(STYLE)
def bland_altman(ref: np.ndarray, pred: np.ndarray, model: str, name: str) -> None:
    """Show signed errors against pair means with sample agreement limits."""
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    ax.scatter((ref + pred) / 2, pred - ref, color=MODEL_COLORS[model], alpha=0.7)
    stats = metrics(ref, pred)
    for key, label in (("loa_high", "Upper"), ("bias", "Bias"), ("loa_low", "Lower")):
        value = stats[key]
        ax.axhline(
            value,
            color="#20354A",
            ls="-" if key == "bias" else "--",
            label=f"{label} {value:.1f}°",
        )
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    ax.set(
        title=model, xlabel="Mean of predicted and reference LL (degrees)", ylabel=ERROR
    )
    publish(fig, name, f"{model} agreement. Dashed lines mark the limits of agreement.")


@mpl.rc_context(STYLE)
def reference_plot(
    ref: np.ndarray, pred: np.ndarray, model: str, name: str, *, residual: bool = False
) -> None:
    """Compare predictions or residuals with the reference."""
    fig = Figure(figsize=(6, 6), layout="constrained")
    ax = fig.subplots()
    ax.scatter(
        ref, pred - ref if residual else pred, color=MODEL_COLORS[model], alpha=0.7
    )
    if residual:
        ax.axhline(0, color="black", ls="--")
        caption = (
            "Signed errors by reference angle. Positive errors indicate overestimation."
        )
    else:
        bounds = [min(ref.min(), pred.min()), max(ref.max(), pred.max())]
        ax.plot(bounds, bounds, "k--")
        ax.set_aspect("equal")
        caption = (
            "Predictions by reference angle. The diagonal marks perfect agreement."
        )
    ax.set(
        title=model,
        xlabel=REFERENCE,
        ylabel=ERROR if residual else "Predicted LL (degrees)",
    )
    publish(fig, name, f"{model} · {caption}")


@mpl.rc_context(STYLE)
def fold_boxplot(scores: dict[str, list[float]], name: str) -> None:
    """Compare distributions of fold MAEs."""
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    boxes = ax.boxplot(
        list(scores.values()),
        tick_labels=list(scores),
        patch_artist=True,
        medianprops={"color": "black"},
    )
    for (model, values), box in zip(scores.items(), boxes["boxes"], strict=True):
        box.set_facecolor(MODEL_COLORS[model])
        box.set_alpha(0.55)
    ax.set_ylabel("Fold MAE (degrees)")
    publish(
        fig, name, "Mean absolute error across validation folds for each predictor."
    )


@mpl.rc_context(STYLE)
def training_curves(
    train: list[float], val: list[float], model: str, name: str
) -> None:
    """Plot epoch MAEs from a training log."""
    fig = Figure(figsize=(7, 4.5), layout="constrained")
    ax = fig.subplots()
    for series, label, style in [(train, "Training", "--"), (val, "Validation", "-")]:
        ax.plot(
            range(1, len(series) + 1),
            series,
            style,
            color=MODEL_COLORS[model],
            label=label,
        )
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    ax.set(title=model, xlabel="Epoch", ylabel="MAE (degrees)")
    ax.legend(frameon=False)
    publish(fig, name, f"{model} training and validation error by epoch.")


@mpl.rc_context(STYLE)
def characteristics_histogram(values: np.ndarray, xlabel: str, name: str) -> None:
    """Plot a numeric cohort characteristic labelled with its units."""
    fig = Figure(figsize=(7, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.hist(values, bins="auto", color="#0072B2", edgecolor="white")
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
    ax.set(xlabel=xlabel, ylabel="Volumes")
    publish(fig, name, f"Distribution of {xlabel} across volumes.")
