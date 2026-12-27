"""Plotting helpers for 16.2. The methods, and the code that runs GPT-2, are in the notebook."""

from collections.abc import Mapping, Sequence
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from matplotlib.colors import LinearSegmentedColormap

INK = "#2B2F36"
MUTED = "#6B7280"
LOSES = "#C93A3A"
GAINS = "#257DE0"
NEW = "#F47230"
SIGNED = LinearSegmentedColormap.from_list("loses_gains", [LOSES, "#F2F2F2", GAINS])
RECIPE_STYLE = {  # color, line style, marker
    "uniform draws": (MUTED, "-", "o"),
    "kernel draws": (GAINS, "-", "o"),
    "uniform + partner": (MUTED, "--", "s"),
    "kernel + partner": (GAINS, "--", "s"),
    "kernel used twice": (LOSES, ":", "X"),
}


def set_plot_style() -> None:
    """The matplotlib defaults every figure in this lesson uses."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 10.5,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
        }
    )


def as_fraction(value: float) -> str:
    """A credit as a simple fraction if it is one ("1/3"), and with two decimals if not."""
    simple = Fraction(value).limit_denominator(24)
    return str(simple) if abs(float(simple) - value) < 1e-9 else f"{value:.2f}"


def signed(value: float) -> str:
    """A number with its sign and two decimals, writing rounding-error zeros as "0"."""
    return "0" if abs(value) < 5e-10 else f"{value:+.2f}"


def boundary_names(labels: Sequence[str]) -> list[str]:
    """Row names for a boundary scan: "none", then the two words on either side of the boundary."""
    return ["none", *(f"{left} | {right}" for left, right in zip(labels, labels[1:]))]


def draw_boundary_map(
    ax: plt.Axes, values: t.Tensor, labels: Sequence[str], limit: float, title: str, fractions: bool, row_names: bool
) -> None:
    """One boundary scan as a heatmap: a row per boundary, a column per player, the boundary as a black line."""
    grid = np.asarray(values, dtype=float)
    ax.imshow(grid, cmap=SIGNED, vmin=-limit, vmax=limit, aspect="auto")
    for (row, column), value in np.ndenumerate(grid):
        color = "white" if abs(value) > 0.62 * limit else INK
        ax.text(column, row, as_fraction(value) if fractions else signed(value), ha="center", va="center", fontsize=9.5, color=color)
    rows, columns = grid.shape
    ax.set_xticks(np.arange(-0.5, columns), minor=True)
    ax.set_yticks(np.arange(-0.5, rows), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="both", length=0)
    for row in range(1, rows):
        ax.plot([row - 0.5, row - 0.5], [row - 0.46, row + 0.46], color="black", linewidth=3.2, solid_capstyle="butt")
    ax.set_xticks(range(columns), labels, fontsize=9.5)
    ax.set_yticks(range(rows), boundary_names(labels) if row_names else [""] * rows, fontsize=9)
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    ax.set_title(title, pad=22)


def plot_boundary_maps(
    maps: Mapping[str, t.Tensor], labels: Sequence[str] | Mapping[str, Sequence[str]], fractions: bool = False
) -> plt.Figure:
    """Boundary scans next to each other on one color scale. Each map is (boundaries, players), its first row without one.

    `labels` are the players' names, or {title: names} if the maps have different players.
    """
    names = labels if isinstance(labels, Mapping) else dict.fromkeys(maps, labels)
    limit = max(float(t.as_tensor(values).abs().max()) for values in maps.values()) or 1.0
    size = max(len(values) for values in maps.values())
    fig, axes = plt.subplots(1, len(maps), figsize=(1.4 + 0.72 * size * len(maps), 0.9 + 0.46 * size), squeeze=False)
    for i, (ax, (title, values)) in enumerate(zip(axes[0], maps.items())):
        draw_boundary_map(ax, values, names[title], limit, title, fractions, row_names=i == 0 or isinstance(labels, Mapping))
        ax.set_xlabel("credit" if fractions else "change in credit, compared with no boundary", fontsize=9)
    axes[0, 0].set_ylabel("where the boundary is")
    fig.tight_layout(w_pad=2.0)
    return fig


def plot_sampling_study(
    study: Mapping[str, Mapping[str, t.Tensor]], budgets: Sequence[int], titles: Mapping[str, str], num_interior: int
) -> plt.Figure:
    """Mean error at equal numbers of model evaluations (not equal runtime), one panel per game, one line per recipe (bars: 95% interval)."""
    fig, axes = plt.subplots(1, len(study), figsize=(12.8, 4.5), squeeze=False)
    for ax, (game, recipes) in zip(axes[0], study.items()):
        for offset, (recipe, errors) in enumerate(recipes.items()):
            color, line, marker = RECIPE_STYLE[recipe]
            mean, half = errors.mean(1), 1.96 * errors.std(1) / errors.shape[1] ** 0.5
            x = np.array(budgets) * (1 + 0.012 * (offset - 2))
            ax.errorbar(x, mean, yerr=half, color=color, linestyle=line, marker=marker, markersize=6, linewidth=2, capsize=2, label=recipe)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets, budgets)
        ax.minorticks_off()
        ax.set_xlabel(f"model evaluations: different coalitions measured (all: {num_interior})")
        ax.set_title(titles[game])
    axes[0, 0].set_ylabel("largest error of any word's credit (mean over samples)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.tight_layout(w_pad=2.0)
    return fig


def plot_quiz_runs(panels: Mapping[str, Mapping[str, float]], ylabels: Sequence[str]) -> plt.Figure:
    """One panel per quiz question. Orange bars (names that start with "*") are the new runs, gray ones the lesson's."""
    fig, axes = plt.subplots(1, len(panels), figsize=(16.0, 4.0))
    for ax, (title, data), ylabel in zip(axes, panels.items(), ylabels, strict=True):
        colors = [NEW if name.startswith("*") else MUTED for name in data]
        ax.bar(range(len(data)), data.values(), color=colors, width=0.62)
        for x, value in enumerate(data.values()):
            ax.annotate(
                f"{round(value, 3):g}", (x, value), xytext=(0, 3 if value >= 0 else -11), textcoords="offset points",
                ha="center", fontsize=8.5,
            )
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(range(len(data)), [name.lstrip("*") for name in data], rotation=25, ha="right", fontsize=8.5)
        ax.margins(y=0.14)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9)
    fig.tight_layout()
    return fig
