"""Figures shared by the notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from src.data import ABNORMAL_CLASSES, FS, LEADS, ROOT

FIGURES_DIR = ROOT / "reports" / "figures"

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
COLORS = {"normal": "#257de0", "abnormal": "#f47230"}

ERROR_CMAP = LinearSegmentedColormap.from_list("error", ["#ffffff", COLORS["abnormal"]])


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.frameon": False,
        }
    )


def save(fig: Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png")


def plot_ecg(signal: np.ndarray, title: str) -> Figure:
    """Draw one (time, 12) recording in mV, leads stacked on a shared time axis."""
    time = np.arange(len(signal)) / FS
    fig, axes = plt.subplots(len(LEADS), 1, figsize=(11, 11), sharex=True)
    for ax, lead, values in zip(axes, LEADS, signal.T, strict=True):
        ax.plot(time, values, color=INK, linewidth=0.9)
        ax.set_ylabel(lead, rotation=0, ha="right", va="center", color=INK)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Time (s)")
    axes[0].set_title(title)
    fig.supylabel("Amplitude (mV); each lead has its own scale", color=MUTED, fontsize=9, x=-0.01)
    fig.tight_layout()
    return fig


def plot_examples(signals: list[np.ndarray], titles: list[str], seconds: float = 2.5) -> Figure:
    """Compare recordings side by side: one column each, one row per lead, one mV scale per row."""
    n = int(seconds * FS)
    time = np.arange(n) / FS
    fig, axes = plt.subplots(
        len(LEADS), len(signals), figsize=(3 * len(signals), 13), sharex=True, sharey="row"
    )
    for column, (signal, title) in enumerate(zip(signals, titles, strict=True)):
        for row, lead in enumerate(LEADS):
            ax = axes[row, column]
            ax.plot(time, signal[:n, row], color=INK, linewidth=1)
            ax.tick_params(labelsize=7)
            if column == 0:
                ax.set_ylabel(lead, rotation=0, ha="right", va="center", color=INK)
        axes[0, column].set_title(title, fontsize=9)
        axes[-1, column].set_xlabel("Time (s)")
    fig.supylabel("Amplitude (mV); scale shared within each row", color=MUTED, fontsize=9, x=-0.01)
    fig.tight_layout()
    return fig


def plot_cohort(counts: dict[str, int], by_split: pd.DataFrame) -> Figure:
    """Draw the cohort flow diagram."""
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.set(xlim=(0, 12), ylim=(0, 8))
    ax.axis("off")

    def box(x, y, width, height, text, edge=MUTED):
        ax.add_patch(
            plt.Rectangle((x, y), width, height, facecolor="white", edgecolor=edge, lw=1.5)
        )
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", linespacing=1.5)

    def arrow(start, end):
        ax.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.2})

    def splits(name):
        row = by_split.loc[name]
        return f"train {row['train']:,} · val {row['val']:,} · test {row['test']:,}"

    box(3.75, 7, 4.5, 0.8, f"All PTB-XL records\nn = {counts['all']:,}")
    box(3.75, 3.9, 4.5, 0.8, f"Analysed\nn = {counts['analysed']:,}")
    arrow((6, 7), (6, 4.7))
    exclusions = [
        (6.0, f"Excluded: no diagnostic class\nn = {counts['excluded_no_class']:,}"),
        (5.0, f"Excluded: flat or saturated lead\nn = {counts['excluded_quality']:,}"),
    ]
    for y, text in exclusions:
        box(7.7, y, 4.1, 0.8, text)
        arrow((6, y + 0.4), (7.7, y + 0.4))

    classes = "\n".join(
        f"{name} {by_split.loc[name, 'total']:,} "
        f"(val {by_split.loc[name, 'val']:,} · test {by_split.loc[name, 'test']:,})"
        for name in ABNORMAL_CLASSES
    )
    groups = [
        ("normal", "Strict normal", "train split fits the models", COLORS["normal"]),
        ("abnormal", "Abnormal", f"{classes}\nclasses overlap", COLORS["abnormal"]),
        ("mixed", "NORM + another class", "not used for fitting;\nreported separately", MUTED),
    ]
    for i, (name, label, note, color) in enumerate(groups):
        x = 0.1 + 4 * i
        text = f"{label}\nn = {by_split.loc[name, 'total']:,}\n{splits(name)}\n\n{note}"
        box(x, 0.2, 3.8, 2.9, text, color)
        arrow((6, 3.9), (x + 1.9, 3.1))
    return fig


def plot_heatmap(
    signal: np.ndarray, reconstruction: np.ndarray, vmax: float, title: str, seconds: float = 10
) -> Figure:
    """Overlay the squared reconstruction error on a normalized (time, 12) ECG.

    Use the same ``vmax`` for every figure, so that colours can be compared between records.
    """
    n = int(seconds * FS)
    x, y = signal[:n], reconstruction[:n]
    error = (x - y) ** 2
    time = np.arange(n) / FS
    fig, axes = plt.subplots(
        len(LEADS),
        1,
        figsize=(11, 11),
        sharex=True,
        layout="constrained",
        gridspec_kw={"hspace": 0},
    )
    for i, (ax, lead) in enumerate(zip(axes, LEADS, strict=True)):
        low = min(x[:, i].min(), y[:, i].min()) - 0.3
        high = max(x[:, i].max(), y[:, i].max()) + 0.3
        image = ax.imshow(
            error[None, :, i],
            extent=(0, seconds, low, high),
            aspect="auto",
            cmap=ERROR_CMAP,
            vmin=0,
            vmax=vmax,
        )
        ax.plot(time, y[:, i], color=COLORS["normal"], linewidth=1, label="reconstruction")
        ax.plot(time, x[:, i], color=INK, linewidth=0.9, label="recorded")
        ax.set_ylabel(lead, rotation=0, ha="right", va="center", color=INK)
        ax.set_yticks([])
        ax.grid(visible=False)
    axes[0].set_title(title)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, borderaxespad=0.1)
    axes[-1].set_xlabel("Time (s)")
    fig.colorbar(image, ax=axes, shrink=0.4, label="Squared error (normalized units)", extend="max")
    return fig
