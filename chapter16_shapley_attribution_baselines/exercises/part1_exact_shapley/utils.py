"""Plotting and sampling helpers for 16.1. The method code (games, Shapley values, leave-one-out) is in the notebook."""

import matplotlib.pyplot as plt
import numpy as np
import torch as t

EXACT = "#B43A32"
ORACLE = "#D39A2C"
BASELINE = "#167D8D"
CONTROL = "#5F6875"

PLAYER_NAMES = ("input", "memory", "router", "readout")


def set_plot_style() -> None:
    """The matplotlib defaults every figure in this lesson uses."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )


def sample_orderings(num_players: int, num_orderings: int, seed: int) -> list[tuple[int, ...]]:
    """`num_orderings` random orderings of the players, each a uniform random permutation (seeded)."""
    generator = t.Generator().manual_seed(seed)
    return [tuple(t.randperm(num_players, generator=generator).tolist()) for _ in range(num_orderings)]


def plot_signature(
    oracle: t.Tensor,
    exact: t.Tensor,
    permutation: t.Tensor,
    leave_one_out: t.Tensor,
    scales: t.Tensor,
    overcount: t.Tensor,
    efficiency_error: t.Tensor,
    context_sizes: list[int],
    marginals: list[float],
    additive_marginals: list[float],
    path: str | None = None,
) -> plt.Figure:
    """Three panels: who gets the credit, what leave-one-out overcounts, and why one context is not an average."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1))
    x = np.arange(len(PLAYER_NAMES))
    width = 0.2
    axes[0].bar(x - 1.5 * width, oracle, width, color=ORACLE, label="dividend oracle")
    axes[0].bar(x - 0.5 * width, exact, width, color=EXACT, label="exact Shapley")
    axes[0].bar(x + 0.5 * width, permutation, width, color="#7A3F8F", label="permutation Shapley")
    axes[0].bar(x + 1.5 * width, leave_one_out, width, color=BASELINE, label="leave-one-out")
    axes[0].axhline(0, color="#B8BDC5", linewidth=1)
    axes[0].set_xticks(x, PLAYER_NAMES)
    axes[0].set_ylabel("attribution")
    axes[0].set_title("Known credit at interaction scale 1")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].plot(scales, overcount, marker="o", color=BASELINE, label="leave-one-out total minus game change")
    axes[1].plot(scales, efficiency_error, marker="o", color=EXACT, label="Shapley total minus game change")
    axes[1].scatter(
        [0], [0], s=140, facecolors="none", edgecolors=CONTROL, linewidths=2, label="additive game (control)", zorder=3
    )
    axes[1].set_xlabel("interaction scale")
    axes[1].set_ylabel("attribution total minus game change")
    axes[1].set_title("Interactions expose overcounting")
    axes[1].legend(frameon=False, fontsize=8)

    offsets = np.linspace(-0.10, 0.10, len(context_sizes))
    axes[2].scatter(
        np.array(context_sizes) + offsets, marginals, color=EXACT, s=45, label="interaction game, each context"
    )
    axes[2].scatter(
        np.array(context_sizes) - offsets,
        additive_marginals,
        color=CONTROL,
        marker="x",
        s=45,
        label="additive game (control), each context",
    )
    axes[2].axhline(float(exact[0]), color=ORACLE, linestyle="--", label="exact Shapley (weighted mean)")
    axes[2].scatter(
        [3], [float(leave_one_out[0])], color=BASELINE, marker="*", s=160, label="leave-one-out (full context only)"
    )
    axes[2].set_xticks([0, 1, 2, 3])
    axes[2].set_ylim(0.5, 4.9)
    axes[2].set_xlabel("players already present when the input arrives")
    axes[2].set_ylabel("input's marginal contribution")
    axes[2].set_title("One context is not an average")
    axes[2].legend(frameon=False, fontsize=7, loc="upper left")

    fig.suptitle("Exact Shapley conserves interaction credit; leave-one-out does not", fontsize=13, fontweight="bold")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=170, bbox_inches="tight")
    return fig


def plot_quiz_runs(
    q1: dict[str, float],
    q2: dict[str, float],
    q3: dict[str, float],
    q4: dict[str, float],
    q5: dict[str, float],
    path: str | None = None,
) -> plt.Figure:
    """One panel per quiz question, each a few bars. Every value comes from the quiz key runs."""
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.6))
    titles = (
        "Q1: leave-one-out surplus",
        "Q2: memory's Shapley value",
        "Q3: Shapley values with the new dividend",
        "Q4: error of 6 sampled orderings",
        "Q5: leave-one-out surplus, scale -1",
    )
    ylabels = ("total minus game change", "attribution", "attribution", "max |sampled - exact|", "total minus game change")
    for ax, data, title, ylabel in zip(axes, (q1, q2, q3, q4, q5), titles, ylabels, strict=True):
        names = list(data)
        values = [data[name] for name in names]
        colors = [CONTROL if "scale 1" in name or "baseline" in name else EXACT for name in names]
        ax.bar(range(len(names)), values, color=colors)
        ax.axhline(0, color="#B8BDC5", linewidth=1)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
