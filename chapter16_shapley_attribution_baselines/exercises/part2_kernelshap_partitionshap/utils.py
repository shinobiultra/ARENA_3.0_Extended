"""Plotting helpers for 16.2. The methods (KernelSHAP, sampling, Owen values) are in the notebook."""

import matplotlib.pyplot as plt
import numpy as np
import torch as t

EXACT = "#B43A32"
PAIRED = "#167D8D"
UNIFORM = "#D39A2C"
CONTROL = "#5F6875"
OWEN = "#7A3F8F"

PLAYER_NAMES = ("embed", "attend", "mlp", "router", "memory", "readout")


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


def plot_signature(
    budgets: list[int],
    paired: t.Tensor,
    uniform: t.Tensor,
    shuffled_mean: float,
    full_table_error: float,
    exact: t.Tensor,
    aligned: t.Tensor,
    misaligned: t.Tensor,
    random_errors: list[float],
    aligned_error: float,
    misaligned_error: float,
    path: str | None = None,
) -> plt.Figure:
    """Three panels: error against budget with its controls, aligned against misaligned groups, 100 random groups.

    `paired` and `uniform` are (len(budgets), num_seeds) tensors of largest player errors.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1))
    for errors, color, label in ((paired, PAIRED, "paired-kernel sample"), (uniform, UNIFORM, "uniform sample")):
        mean, std = errors.mean(dim=1), errors.std(dim=1)
        axes[0].plot(budgets, mean, marker="o", color=color, label=label)
        axes[0].fill_between(budgets, mean - std, mean + std, color=color, alpha=0.16)
    axes[0].axhline(shuffled_mean, color=CONTROL, linestyle="--", label="shuffled-value control (all 62 rows)")
    axes[0].scatter([62], [full_table_error], color=EXACT, marker="*", s=150, label="full table (62 rows)", zorder=3)
    axes[0].set_xlabel("coalitions evaluated (budget)")
    axes[0].set_ylabel("largest player error vs exact Shapley")
    axes[0].set_title("KernelSHAP error against budget (50 seeds)")
    axes[0].legend(frameon=False, fontsize=7, loc="center right")

    x, width = np.arange(len(PLAYER_NAMES)), 0.27
    axes[1].bar(x - width, exact, width, color=EXACT, label="exact Shapley")
    axes[1].bar(x, aligned, width, color=PAIRED, label="aligned groups")
    axes[1].bar(x + width, misaligned, width, color=UNIFORM, label="misaligned groups")
    axes[1].axhline(0, color="#B8BDC5", linewidth=1)
    axes[1].set_xticks(x, PLAYER_NAMES, rotation=25)
    axes[1].set_ylabel("player credit")
    axes[1].set_title("Owen values: the grouping moves credit")
    axes[1].legend(frameon=False, fontsize=7)

    bins = np.linspace(-0.01, 0.325, 12)
    axes[2].hist(random_errors, bins=bins, color=CONTROL, alpha=0.78, label="100 random balanced groupings")
    axes[2].axvline(aligned_error, color=PAIRED, linewidth=2, label="aligned groups")
    axes[2].axvline(misaligned_error, color=UNIFORM, linestyle="--", linewidth=2, label="misaligned groups")
    axes[2].set_xlabel("largest player error vs exact Shapley")
    axes[2].set_ylabel("number of groupings")
    axes[2].set_title("Most random groupings are wrong")
    axes[2].legend(frameon=False, fontsize=7)
    fig.suptitle(
        "KernelSHAP needs a sampling control; PartitionSHAP needs a grouping control", fontsize=13, fontweight="bold"
    )
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=170, bbox_inches="tight")
    return fig


def plot_play(
    oracle: t.Tensor,
    estimates: dict[str, t.Tensor],
    errors: dict[str, float],
    highlight: str,
    title: str,
    path: str | None = None,
) -> plt.Figure:
    """Left: every method's credit for every player. Right: each method's largest player error."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), constrained_layout=True)
    axes[0].plot(range(len(oracle)), oracle, color=EXACT, marker="*", linewidth=2.5, markersize=12, label="exact Shapley")
    for name, estimate in estimates.items():
        axes[0].plot(
            range(len(oracle)), estimate, marker="o", linewidth=2.5 if name == highlight else 1, alpha=0.85, label=name
        )
    axes[0].set_xticks(range(len(oracle)), PLAYER_NAMES, rotation=20)
    axes[0].set(xlabel="player", ylabel="credit", title="Credit from every method")
    axes[0].legend(fontsize=7)
    names = list(errors)
    axes[1].bar(range(len(names)), list(errors.values()), color=[CONTROL, PAIRED, UNIFORM, OWEN, PAIRED, CONTROL])
    axes[1].set_xticks(range(len(names)), names, rotation=25, ha="right")
    axes[1].set(ylabel="largest player error vs exact Shapley", title="How far each method is from exact")
    fig.suptitle(title)
    if path is not None:
        fig.savefig(path, dpi=160)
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
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.8))
    titles = (
        "Q1: paired sampling, budget 48",
        "Q2: budget 12, three methods",
        "Q3: aligned groups, new pair",
        "Q4: share of 2/2/2 groupings exact",
        "Q5: no constraint, plain fit",
    )
    ylabels = ("largest error (mean of 50 seeds)", "largest error (mean of 50 seeds)", "largest error", "share", "largest error")
    for ax, data, title, ylabel in zip(axes, (q1, q2, q3, q4, q5), titles, ylabels, strict=True):
        names = list(data)
        ax.bar(range(len(names)), [data[name] for name in names], color=[CONTROL if "control" in n or "constraint" in n else EXACT for n in names])
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig
