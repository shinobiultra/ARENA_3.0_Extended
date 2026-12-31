"""Drawing helpers for 18.2: wires of a small network, curves on the edges of a KAN, and heatmaps of its parts.

The methods the lesson teaches (wiring cost, reordering, cuts, splines, product shares, trees) are in the notebook.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor

BLUE = "#2F5FA8"
RED = "#B43A32"
TEAL = "#167D8D"
GOLD = "#D39A2C"
GREY = "#8A929C"
GROUP_COLOURS = (TEAL, GOLD)


def set_plot_style() -> None:
    """The matplotlib defaults every figure in this lesson uses."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )


def draw_wires(
    ax,
    net: dict[str, list[Tensor]],
    title: str,
    inputs: tuple[str, ...] = ("a", "b", "c", "d"),
    outputs: tuple[str, ...] = ("output 1", "output 2"),
    groups: list[Tensor] | None = None,
) -> None:
    """Draw every weight as a line: thicker and darker = larger, blue = positive, red = negative.

    Neurons sit at the horizontal places the wiring cost uses. `groups` colours the hidden neurons (True = group 1).
    The dashed line is the middle of the picture.
    """
    weights = net["W"]
    sizes = [weights[0].shape[1]] + [w.shape[0] for w in weights]
    places = [(np.arange(n) + 0.5) / n for n in sizes]
    for level, w in enumerate(weights):
        largest = w.abs().max().item()
        for target in range(w.shape[0]):
            for source in range(w.shape[1]):
                value = w[target, source].item()
                strength = abs(value) / largest
                if strength < 0.02:
                    continue
                ax.plot(
                    [places[level][source], places[level + 1][target]],
                    [level, level + 1],
                    color=BLUE if value > 0 else RED,
                    lw=2.5 * strength,
                    alpha=min(1.0, 0.15 + strength),
                    zorder=1,
                )
    for level, xs in enumerate(places):
        colours = ["black"] * len(xs)
        if groups is not None and 0 < level < len(sizes) - 1:
            colours = [GROUP_COLOURS[0] if first else GROUP_COLOURS[1] for first in groups[level - 1].tolist()]
        ax.scatter(xs, [level] * len(xs), s=55, c=colours, edgecolors="black", linewidths=0.6, zorder=2)
    for x, name in zip(places[0], inputs):
        ax.text(x, -0.22, name, ha="center", va="top")
    for x, name in zip(places[-1], outputs):
        ax.text(x, len(sizes) - 1 + 0.18, name, ha="center", va="bottom")
    ax.axvline(0.5, color=GREY, ls="--", lw=1, zorder=0)
    ax.set(title=title, xlim=(0, 1), ylim=(-0.6, len(sizes) - 0.4))
    ax.axis("off")


def dot_plot(ax, rows: dict[str, list[float]], colours: dict[str, str] | None = None) -> None:
    """One row per name, one dot per seed, and a black bar at the median."""
    for y, (name, values) in enumerate(rows.items()):
        jitter = np.linspace(-0.16, 0.16, len(values))
        colour = (colours or {}).get(name, BLUE)
        ax.scatter(values, y + jitter, s=28, color=colour, alpha=0.8, zorder=2)
        ax.plot([np.median(values)] * 2, [y - 0.3, y + 0.3], color="black", lw=2, zorder=3)
    ax.set_yticks(range(len(rows)), list(rows))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)


@t.no_grad()
def draw_curves(net, x: Tensor, title: str):
    """Plot the six curves of a KAN with two inputs, two hidden nodes and one output, over the values that occur.

    Each curve is shifted to have mean zero. A constant can move from one curve to another without changing the output.
    """
    _, (inner, outer) = net(x)
    arriving = inner.sum(-1)
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.6), layout="constrained")
    limits = [1.1 * max((e - e.mean(0)).abs().max().item() for e in [edges]) for edges in (inner, outer)]
    for node in range(2):
        panels = [
            (x[:, 0], inner[:, node, 0], "x", f"x to node {node + 1}", limits[0], BLUE),
            (x[:, 1], inner[:, node, 1], "y", f"y to node {node + 1}", limits[0], BLUE),
            (
                arriving[:, node],
                outer[:, 0, node],
                f"sum arriving at node {node + 1}",
                f"node {node + 1} to output",
                limits[1],
                TEAL,
            ),
        ]
        for ax, (u, v, label, name, limit, colour) in zip(axes[node], panels):
            order = u.argsort()
            ax.plot(u[order], (v - v.mean())[order], color=colour, lw=2)
            ax.axhline(0, color=GREY, lw=0.6)
            ax.set(xlabel=label, title=name, ylim=(-limit, limit))
    axes[0, 0].set_ylabel("value sent on")
    axes[1, 0].set_ylabel("value sent on")
    fig.suptitle(title)
    return fig


def heatmap(ax, values: Tensor, title: str, limit: float = 1.0):
    """Show a function of (x, y) sampled on a square grid, with its mean removed."""
    side = int(len(values) ** 0.5)
    picture = (values - values.mean()).reshape(side, side).detach().numpy()
    image = ax.imshow(picture.T, origin="lower", extent=(-1, 1, -1, 1), vmin=-limit, vmax=limit, cmap="RdBu_r")
    ax.set(title=title, xticks=[-1, 0, 1], yticks=[-1, 0, 1], xlabel="x")
    return image


def square_grid(side: int = 61) -> Tensor:
    """All (x, y) pairs on a side-by-side grid over [-1, 1]^2, x changing slowest."""
    axis = t.linspace(-1, 1, side)
    return t.cartesian_prod(axis, axis)
