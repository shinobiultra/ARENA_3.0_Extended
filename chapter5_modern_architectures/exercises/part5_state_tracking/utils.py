"""Plumbing for 5.5: positions and plots. The methods of the lesson are in the notebook."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor

BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8c8c8c", "#8172b3"
MODEL_COLORS = {"Mamba": BLUE, "Mamba, negative eigenvalues": GREEN, "Transformer": ORANGE}


def sinusoidal_positions(seq_len: int, d_model: int) -> Tensor:
    """The fixed sine and cosine position code of the original Transformer, shape (seq_len, d_model).

    It is defined at every position, so the Transformer can be run on sequences longer than it was trained on.
    """
    position = t.arange(seq_len, dtype=t.float32)[:, None]
    frequency = t.exp(-math.log(10000.0) * t.arange(0, d_model, 2, dtype=t.float32) / d_model)
    codes = t.zeros(seq_len, d_model)
    codes[:, 0::2] = t.sin(position * frequency)
    codes[:, 1::2] = t.cos(position * frequency)
    return codes


def plot_exact_trajectory(tokens: Tensor, states: Tensor, vocab: dict[int, str], title: str) -> None:
    """One sequence: its states against position, with each token's symbol marked."""
    positions = np.arange(tokens.shape[0])
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.step(positions, states.numpy(), where="mid", linewidth=2.0, color=BLUE)
    for token, color in zip(sorted(vocab), (RED, PURPLE)):
        mask = (tokens == token).numpy()
        ax.scatter(positions[mask], states.numpy()[mask], color=color, edgecolor="white", zorder=3, label=f"token {token}: {vocab[token]}")
    ax.set(title=title, xlabel="position", ylabel="state")
    ax.set_yticks(range(int(states.max()) + 1))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, ncol=2)
    plt.tight_layout()
    plt.show()


def plot_training_losses(losses: dict[str, list[float]], title: str) -> None:
    """Training cross-entropy against step for each model on one task."""
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for name, values in losses.items():
        ax.plot(values, color=MODEL_COLORS.get(name, GREY), label=name)
    ax.set(title=title, xlabel="optimizer step", ylabel="cross-entropy", yscale="log")
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_length_accuracy(
    results: dict[str, dict[str, dict[int, list[float]]]],
    baselines: dict[str, dict[int, float]],
    controls: dict[str, dict[int, float]],
    train_length: int,
) -> None:
    """Accuracy against test length, one panel per task.

    `results[task][model][length]` is a list over seeds (line = mean, band = min to max, dots = seeds);
    `baselines[task][length]` is the majority-class accuracy and `controls[task][length]` a Mamba trained on shuffled labels.
    """
    fig, axes = plt.subplots(1, len(results), figsize=(6.2 * len(results), 4.0), sharey=True)
    for ax, (task, per_model) in zip(np.atleast_1d(axes), results.items()):
        for name, per_length in per_model.items():
            lengths = sorted(per_length)
            values = np.array([per_length[length] for length in lengths])
            color = MODEL_COLORS.get(name, GREY)
            ax.plot(lengths, values.mean(axis=1), "-o", color=color, label=name, zorder=3)
            ax.fill_between(lengths, values.min(axis=1), values.max(axis=1), color=color, alpha=0.18)
        ax.plot(sorted(baselines[task]), [baselines[task][k] for k in sorted(baselines[task])], "--", color=GREY, label="majority class")
        ax.plot(sorted(controls[task]), [controls[task][k] for k in sorted(controls[task])], ":", color=RED, label="Mamba, shuffled labels")
        ax.axvline(train_length, color="black", lw=0.8, alpha=0.5)
        ax.text(train_length + 0.5, 0.02, "trained here", fontsize=8, alpha=0.7)
        ax.set(title=task, xlabel="test sequence length", ylim=(0, 1.04))
    np.atleast_1d(axes)[0].set_ylabel("accuracy over every position")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.show()


def plot_probe_bars(values: dict[str, float], majority: float) -> None:
    """Probe accuracies as bars, with the shuffled-label control and the majority level on the same axes."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    colors = [GREEN, GREEN, GREEN, RED]
    bars = ax.bar(list(values), list(values.values()), color=colors[: len(values)])
    ax.bar_label(bars, fmt="%.3f", padding=2)
    ax.axhline(majority, color=GREY, linestyle="--", label="majority class")
    ax.set(ylabel="depth accuracy", ylim=(0, 1.1), title="Probe on the recurrent state")
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_transplant(donor: Tensor, runs: dict[str, Tensor], matches: dict[str, float]) -> None:
    """The depth each run predicts after the edit, row by row, next to the exact donor depth."""
    rows = {"exact donor": donor, **runs}
    grid = t.stack(list(rows.values())).numpy()
    fig, ax = plt.subplots(figsize=(8, 2.6))
    image = ax.imshow(grid, aspect="auto", cmap="viridis", vmin=0, vmax=3)
    ax.set_yticks(range(len(rows)), [f"{name}\n(match {matches[name]:.2f})" if name in matches else name for name in rows])
    ax.set(xlabel="steps after the edit", title="Predicted depth after the state edit")
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            ax.text(col, row, int(grid[row, col]), ha="center", va="center", color="white", fontsize=9)
    fig.colorbar(image, ax=ax, ticks=range(4), label="depth")
    plt.tight_layout()
    plt.show()


def plot_first_below(accuracy_by_position: Tensor, threshold: float, title: str) -> None:
    """Accuracy at each position, with the threshold line."""
    fig, ax = plt.subplots(figsize=(9, 2.8))
    ax.plot(accuracy_by_position.numpy(), color=BLUE)
    ax.axhline(threshold, color=RED, linestyle="--", label=f"{threshold}")
    ax.set(ylim=(0, 1.03), xlabel="position", ylabel="accuracy", title=title)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()


def plot_error_heatmap(rates: Tensor, bin_width: int) -> None:
    """Error rate by true depth (rows) and position bin (columns)."""
    fig, ax = plt.subplots(figsize=(9, 3.4))
    image = ax.imshow(rates.numpy(), aspect="auto", cmap="Reds", vmin=0, vmax=1.0)
    ax.set(
        title="Error rate by true depth and position bin",
        xlabel=f"position bin (width {bin_width})",
        ylabel="true depth",
        yticks=range(rates.shape[0]),
        xticks=range(rates.shape[1]),
        xticklabels=[f"{bin_width * i}-{bin_width * i + bin_width - 1}" for i in range(rates.shape[1])],
    )
    for row in range(rates.shape[0]):
        for col in range(rates.shape[1]):
            value = float(rates[row, col])
            if np.isfinite(value):
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if value > 0.5 else "black")
    fig.colorbar(image, ax=ax, label="error rate")
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(values: dict[str, float], title: str, ylabel: str, reference: dict[str, float] | None = None) -> None:
    """One bar per quiz run."""
    fig, ax = plt.subplots(figsize=(10, 3.4))
    colors = [ORANGE if name.startswith("your run") else BLUE for name in values]
    bars = ax.bar(list(values), list(values.values()), color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
    for label, level in (reference or {}).items():
        ax.axhline(level, color=GREY, linestyle="--", lw=1, label=label)
    ax.set(title=title, ylabel=ylabel, ylim=(0, 1.1))
    ax.tick_params(axis="x", labelsize=8)
    if reference:
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.show()
