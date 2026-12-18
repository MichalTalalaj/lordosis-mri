"""Shared figure style, ground-truth figures and private QC overlays."""

import os
from contextvars import ContextVar
from pathlib import Path
from textwrap import fill

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text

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
        f"{MODEL_NAMES[model]}   |   {band.capitalize()} absolute error",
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


REPORT_DIR = ContextVar("report_dir", default=None)
MODEL_NAMES = {
    "train_mean": "Mean baseline",
    "resnet18": "ResNet-18",
    "dino_frozen": "DINOv2 (frozen)",
    "dino_ft2": "DINOv2 (fine-tuned, 2 blocks)",
}


def publish(fig: Figure, name: str, caption: str) -> None:
    """Export both slide formats and update the figure catalogue by filename."""
    directory = REPORT_DIR.get() or FIGURES
    directory.mkdir(parents=True, exist_ok=True)
    if REPORT_DIR.get():
        canvas = FigureCanvasAgg(fig)
        canvas.mpl_connect(
            "draw_event", lambda event: check_layout(fig, event.renderer, minimum=10)
        )
    for fmt in ("png", "pdf"):
        # Avoid timestamp-only changes when regenerating identical figures.
        metadata = {"CreationDate": None} if fmt == "pdf" else None
        fig.savefig(
            directory / f"{name}.{fmt}", bbox_inches="tight", dpi=200, metadata=metadata
        )
    if REPORT_DIR.get():
        return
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
    ax.set_yticks(range(len(scores)), [MODEL_NAMES[m] for m in scores])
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
    fig = Figure(figsize=(16, 5), layout="constrained")
    axes = fig.subplots(1, len(histories), sharey=True)
    for ax, (model, history) in zip(axes, histories.items(), strict=True):
        x, y = zip(*sorted(history.items()), strict=True)
        ax.scatter(x, y, color=MODEL_COLORS[model], alpha=0.7)
        ax.step(x, np.minimum.accumulate(y), where="post", color=MODEL_COLORS[model])
        ax.set(title=MODEL_NAMES[model], xlabel="Trial number")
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
    fig = Figure(figsize=(10, 5), layout="constrained")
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
        title=MODEL_NAMES[model],
        xlabel="Mean of predicted and reference LL (degrees)",
        ylabel=ERROR,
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
        title=MODEL_NAMES[model],
        xlabel=REFERENCE,
        ylabel=ERROR if residual else "Predicted LL (degrees)",
    )
    publish(fig, name, f"{model} · {caption}")


@mpl.rc_context(STYLE)
def fold_boxplot(scores: dict[str, list[float]], name: str) -> None:
    """Compare distributions of fold MAEs."""
    fig = Figure(figsize=(10, 5), layout="constrained")
    ax = fig.subplots()
    boxes = ax.boxplot(
        list(scores.values()),
        tick_labels=[MODEL_NAMES[m] for m in scores],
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
    ax.set(title=MODEL_NAMES[model], xlabel="Epoch", ylabel="MAE (degrees)")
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


def refresh_plots(
    folder: Path, test: dict, histories: dict, scores: dict, confidence: float
) -> None:
    """Rebuild public plots that previously displayed machine identifiers."""
    import json

    token = REPORT_DIR.set(folder)
    try:
        base = "train_mean"
        folds = json.loads(Path("runs/T07/metrics.json").read_text())["fold_mae"]
        baseline = pd.read_csv("runs/T07/predictions.csv")
        fold_boxplot(folds, "OOF_train_mean_folds")
        for i, m in enumerate(histories, 8):
            root = Path("runs") / m / "original"
            df = pd.read_csv(root / "predictions.csv")
            task = f"T{i:02}"
            if i == 8:
                dev = baseline.merge(df[["alias", "fold", "ref"]], validate="1:1")
                for residual, kind in enumerate(("scatter", "residual")):
                    reference_plot(
                        dev.ref.to_numpy(),
                        dev.pred.to_numpy(),
                        base,
                        "OOF_train_mean_" + kind,
                        residual=bool(residual),
                    )
                bland_altman(
                    dev.ref.to_numpy(),
                    dev.pred.to_numpy(),
                    base,
                    "OOF_train_mean_agreement",
                )
            bland_altman(df.ref.to_numpy(), df.pred.to_numpy(), m, task + "_agreement")
            errors = abs(df.pred - df.ref).groupby(df.fold).mean()
            fold_boxplot({m: errors.tolist(), **folds}, task + "_folds")
            for k in errors.index:
                log = pd.read_csv(root / f"fold{k}/epochs.csv")
                training_curves(
                    log.train_mae.tolist(),
                    log.val_mae.tolist(),
                    m,
                    f"{task}_curve_fold{k}",
                )
        test_mae(scores, confidence)
        for m, (x, y) in test.items():
            bland_altman(x, y, m, f"T12_{m}_agreement")
            for residual, kind in enumerate(("scatter", "residual")):
                reference_plot(x, y, m, f"T12_{m}_{kind}", residual=bool(residual))
        tuning_history(histories)
    finally:
        REPORT_DIR.reset(token)


INK = "#20354A"
MAE = "Mean absolute error (degrees)"


def slide(
    title: str, note: str, rows: int = 1, cols: int = 1, left: float = 0.32
) -> tuple:
    """Keep title and subtitle above a fixed widescreen plotting region."""
    fig = Figure(figsize=(16, 9), dpi=200)
    fig.text(0.05, 0.91, title, fontsize=29, weight="bold", color=INK)
    fig.text(0.05, 0.85, note, fontsize=17, color=INK)
    axes = fig.subplots(rows, cols, sharex=rows > 1, sharey=True, squeeze=False)
    fig.subplots_adjust(
        left=left, right=0.96, bottom=0.14, top=0.76, hspace=0.35, wspace=0.12
    )
    for ax in axes.flat:
        ax.grid(axis="x", color="#E1E7EC")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=9)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#CED6DD")
    return fig, axes.ravel()


def check_layout(fig: Figure, renderer, minimum: int = 14) -> int:
    """Check all visible text within the canvas, including ticks and legends."""
    boxes = []
    hidden = set()
    for ax in fig.axes:
        if minimum >= 14 and ax.get_title() and ax.title.get_fontsize() < 18:
            raise ValueError("Small panel title")
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            hidden.update(
                t.label1 for t in axis.get_major_ticks() if not lo <= t.get_loc() <= hi
            )
    for t in fig.findobj(Text):
        if t in hidden:
            continue
        if not t.get_visible() or not t.get_text().strip():
            continue
        b = t.get_window_extent(renderer)
        if b.width == 0 or b.height == 0:
            continue
        if t.get_fontsize() < minimum or not (
            fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max)
        ):
            raise ValueError(f"Clipped or small label {t.get_text()} {b}")
        for other, label in boxes:
            if b.overlaps(other):
                raise ValueError(f"Overlapping labels {label} and {t.get_text()}")
        boxes.append((b, t.get_text()))
    return len(boxes)


@mpl.rc_context(
    {
        **STYLE,
        "font.size": 16,
        "axes.titlesize": 18,
        "text.color": INK,
        "axes.labelcolor": INK,
    }
)
def presentation(
    out: Path,
    data: dict,
    test: dict,
    histories: dict,
    cv: dict,
    groups: dict,
    overlap: list,
    area: float,
) -> dict:
    """Render the checked slide data and verify plotted coordinates."""
    folder = out / "figures/slides"
    folder.mkdir(exist_ok=True)
    counts = {"labels": 0, "values": 0, "figures": 0}

    def compare(actual, expected) -> None:
        np.testing.assert_array_equal(actual, expected)
        counts["values"] += np.size(expected)

    def save(name: str) -> None:
        canvas = FigureCanvasAgg(fig)
        checked = []
        canvas.mpl_connect(
            "draw_event",
            lambda event: checked.append(check_layout(fig, event.renderer)),
        )

        fig.savefig(folder / f"{name}.png")
        fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None})
        if len(checked) != 2 or checked[0] != checked[1]:
            raise ValueError(f"Inconsistent labels in {name}: {checked}")
        if fig.get_figwidth() / fig.get_figheight() != 16 / 9:
            raise ValueError("Incorrect slide aspect ratio")
        counts["labels"] += sum(checked)
        counts["figures"] += 1

    def dot(y: float, triple: list, m: str = "", open_dot: bool = False) -> None:
        v, lo, hi = triple
        color = MODEL_COLORS.get(m, INK)
        line = ax.hlines(y, lo, hi, color=color, lw=3)
        (point,) = ax.plot(
            v, y, "o", ms=13, mew=3, mfc="white" if open_dot else color, color=color
        )
        compare([point.get_xdata()[0], *line.get_segments()[0][:, 0]], triple)

    def rows(labels: list, xlabel: str = MAE) -> None:
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.45, -0.55)
        ax.set_xlabel(xlabel, labelpad=15)
        ax.set_xlim(left=0)

    ci = f"{data['confidence']:.0%} confidence intervals"
    scores = data["overall"]
    labels = list(MODEL_NAMES.values())
    fig, (ax,) = slide(
        "Cross-validation before and after tuning",
        f"Pooled out-of-fold MAE with {ci}   ·   Open dots before tuning, filled dots after",
    )
    line = ax.axvline(cv["train_mean"][0][0], ls="--", color=MODEL_COLORS["train_mean"])
    compare(line.get_xdata()[0], cv["train_mean"][0][0])
    for i, (m, (before, after)) in enumerate(cv.items()):
        dot(i - 0.13, before, m, True)
        dot(i + 0.13, after, m)
    rows(labels)
    save("cv_comparison")

    fig, (ax,) = slide(
        "Test error by predictor",
        f"n = {data['volumes']}   ·   Patient-group bootstrap, {ci}   ·   Lower is better",
    )
    for i, m in enumerate(MODEL_NAMES):
        stat = scores[m]["mae"]
        dot(i, [stat["value"], *stat["ci"]], m)
        t = ax.annotate(
            f"{stat['value']:.1f}°",
            (stat["value"], i),
            xytext=(0, 18),
            textcoords="offset points",
            ha="center",
            weight="bold",
            color=MODEL_COLORS[m],
        )
        compare(float(t.get_text()[:-1]), round(stat["value"], 1))
    rows(labels)
    save("test_mae")

    fig, (ax,) = slide(
        "Paired differences in test MAE",
        f"Positive values favour the second predictor   ·   {ci}, unadjusted for multiple comparisons",
        left=0.49,
    )
    ax.axvline(0, color=INK, ls="--")
    pairs = []
    for i, (key, stat) in enumerate(data["paired"].items()):
        pairs.append("  −  ".join(MODEL_NAMES[m] for m in key.split(" minus ")))
        dot(i, [stat["value"], *stat["ci"]])
    rows(pairs, "First MAE minus second MAE (degrees)")
    ax.set_xlim(left=min(s["ci"][0] for s in data["paired"].values()) - 0.4)
    save("paired_differences")

    fig, (ax,) = slide(
        "Saliency inside the L1 and S1 regions",
        f"Mean share with {ci}   ·   Dashed line shows uniform coverage ({area:.1f}%)",
        left=0.42,
    )
    compare(ax.axvline(area, color=INK, ls="--").get_xdata()[0], area)
    names = []
    for i, (m, method, stats) in enumerate(overlap):
        names.append(f"{MODEL_NAMES[m]}  ·  {method}")
        dot(i, stats, m)
    rows(names, "Share of saliency (%)")
    save("saliency_overlap")

    fig, (ax,) = slide(
        "Test error by sex and age  ·  exploratory",
        f"MAE with {ci}   ·   Age bands in years",
        left=0.2,
    )
    fig.subplots_adjust(bottom=0.22)
    for i, stats in enumerate(groups.values()):
        for j, m in enumerate(MODEL_NAMES):
            dot(i + (j - 1.5) * 0.2, stats[m], m)
    rows(list(groups))
    fig.legend(
        [
            mpl.lines.Line2D([], [], marker="o", ms=11, ls="", color=c)
            for c in MODEL_COLORS.values()
        ],
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
    )
    save("subgroups")

    fig, axes = slide(
        "Validation error during tuning",
        "Dots show completed trials. The step line tracks the best mean fold MAE so far.",
        cols=3,
        left=0.09,
    )
    for ax, (m, h) in zip(axes, histories.items(), strict=True):
        x, y = zip(*sorted(h.items()), strict=True)
        points = ax.scatter(x, y, s=58, color=MODEL_COLORS[m], alpha=0.75)
        compare(points.get_offsets(), np.column_stack((x, y)))
        (line,) = ax.step(
            x, np.minimum.accumulate(y), where="post", color=MODEL_COLORS[m], lw=3
        )
        compare(line.get_ydata(), [min(y[: i + 1]) for i in range(len(y))])
        ax.set_title(MODEL_NAMES[m], pad=14)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, nbins=5))
    axes[0].set_ylabel("Mean fold MAE (degrees)")
    fig.supxlabel("Trial number", y=0.04)
    save("tuning_history")

    for agreement in (False, True):
        title = (
            "Bland–Altman agreement"
            if agreement
            else "Predicted and reference lordosis"
        )
        note = (
            "Solid lines show bias. Dashed lines show the limits of agreement."
            if agreement
            else "The diagonal marks perfect agreement. The circled case is outside development range."
        )
        fig, axes = slide(title, note, 2, 2, left=0.09)
        for ax, (m, (ref, pred)) in zip(axes, test.items(), strict=True):
            color = MODEL_COLORS[m]
            label = MODEL_NAMES[m]
            if agreement:
                for key in ("bias", "loa_low", "loa_high"):
                    v = scores[m][key]["value"]
                    compare(
                        ax.axhline(
                            v, color=INK, ls="-" if key == "bias" else "--"
                        ).get_ydata()[0],
                        v,
                    )
                points = ax.scatter((ref + pred) / 2, pred - ref, color=color, s=55)
                a, b = points.get_offsets().T
                np.testing.assert_allclose([a - b / 2, a + b / 2], [ref, pred])
                counts["values"] += 2 * len(ref)
            else:
                points = ax.scatter(ref, pred, color=color, s=55)
                compare(points.get_offsets(), np.column_stack((ref, pred)))
                ax.plot(
                    [ref.min(), ref.max()],
                    [ref.min(), ref.max()],
                    ls="--",
                    color=INK,
                    zorder=0,
                )
                k = ref.argmin()
                ax.scatter(
                    ref[k], pred[k], s=240, facecolors="none", edgecolors=INK, lw=2
                )
                label += f"   ·   MAE {scores[m]['mae']['value']:.1f}°"
            ax.set_title(label, pad=10, color=color)
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
        fig.supxlabel(
            "Mean of predicted and reference LL (degrees)" if agreement else REFERENCE,
            y=0.035,
        )
        fig.supylabel(ERROR if agreement else "Predicted LL (degrees)", x=0.015)
        save("bland_altman_grid" if agreement else "test_scatter_grid")
    return counts
