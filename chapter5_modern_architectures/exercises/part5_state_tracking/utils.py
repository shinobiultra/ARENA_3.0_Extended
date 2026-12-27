"""Plots for 5.5. The methods of the lesson are in the notebook."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from torch import Tensor

BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8c8c8c", "#8172b3"
KIND_COLORS = {"Mamba": BLUE, "signed Mamba": GREEN, "Transformer": ORANGE}


def print_answers(tokens: Tensor, states: Tensor, answers: dict[str, Tensor], symbols: str = "01") -> None:
    """One string, its true states, and for every model a dot where it is right and an X where it is wrong."""
    width = max(len(name) for name in ("true state", *answers)) + 2
    print(f"{'string':<{width}}{''.join(symbols[int(token)] for token in tokens)}")
    print(f"{'true state':<{width}}{''.join(str(int(state)) for state in states)}")
    for name, given in answers.items():
        print(f"{name:<{width}}{''.join('.' if bool(right) else 'X' for right in given == states)}")


def plot_position_accuracy(curves: dict[str, dict[int, Tensor]], train_length: int, chance: float) -> None:
    """Accuracy at every position. One panel per kind of model, one thin line per seed."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5.6 * len(curves), 3.4), sharey=True, squeeze=False)
    for ax, (name, seeds) in zip(axes[0], curves.items()):
        for i, curve in enumerate(seeds.values()):
            ax.plot(np.arange(1, len(curve) + 1), curve.numpy(), color=KIND_COLORS[name], lw=1.3, alpha=0.6, label=("one line per seed" if len(seeds) > 1 else None) if i == 0 else None)
        ax.axhline(chance, color=GREY, ls="--", lw=1.2, label="guessing")
        ax.axvline(train_length, color="black", lw=0.8)
        ax.text(train_length + 1, 0.03, "length of the training strings", fontsize=8)
        ax.set(title=f"{name}, {len(seeds)} seed{'s' if len(seeds) > 1 else ''}", xlabel="number of bits read", ylim=(0, 1.04))
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0][0].set_ylabel("share of strings answered right")
    plt.tight_layout()
    plt.show()


def plot_multipliers(a: Tensor, tokens: Tensor) -> None:
    """The multipliers of some numbers of memory (rows) while the model reads one string (columns)."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    image = ax.imshow(a.T.numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(tokens)), tokens.tolist())
    ax.set(xlabel="the string", ylabel=f"{a.shape[1]} numbers of memory", yticks=[], title="By what is each number multiplied at each token?")
    fig.colorbar(image, ax=ax, label="multiplier")
    plt.tight_layout()
    plt.show()


def plot_traces(memory: Tensor, numbers: list[int], tokens: Tensor, parity: Tensor) -> None:
    """The value of a few numbers after every token of one string, coloured by the true parity."""
    fig, axes = plt.subplots(len(numbers), 1, figsize=(11, 1.55 * len(numbers) + 0.6), sharex=True, squeeze=False)
    colors = [RED if odd else BLUE for odd in parity]
    for ax, number in zip(axes[:, 0], numbers):
        ax.bar(range(len(tokens)), memory[:, number].numpy(), color=colors, width=0.85)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel(f"no. {number}")
    axes[-1, 0].set_xticks(range(len(tokens)), tokens.tolist())
    axes[-1, 0].set_xlabel("the string")
    axes[0, 0].set_title("The value of four numbers after every token")
    axes[0, 0].legend(handles=[Patch(color=RED, label="odd number of 1s so far"), Patch(color=BLUE, label="even")], frameon=False, ncol=2, fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.show()


def plot_one_number(agreement: Tensor, alone: list[float], label: int) -> None:
    """For every number of memory: its agreement with the parity, and the accuracy of the model if only this number is kept."""
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.scatter(agreement.numpy(), alone, s=18, color=GREEN, alpha=0.6, label="one dot per number of memory")
    ax.axhline(0.5, color=GREY, ls="--", lw=1.2, label="guessing")
    ax.annotate(f"no. {label}", (float(agreement[label]), alone[label]), xytext=(-52, -4), textcoords="offset points", fontsize=9)
    ax.set(xlabel="agreement with the parity one token late", ylabel="accuracy with only this number", ylim=(0, 1.05), title="Throw away 511 of 512 numbers")
    ax.legend(frameon=False, fontsize=8, loc="lower center")
    plt.tight_layout()
    plt.show()


def plot_factors(factors: list[float], accuracies: dict[str, list[float]]) -> None:
    """Accuracy after the edit against the factor that the memory was multiplied by."""
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for (name, values), color, marker in zip(accuracies.items(), (ORANGE, GREY), ("o", "s")):
        ax.plot(factors, values, color=color, marker=marker, lw=2, ms=5, label=f"{name} multiplied")
    ax.axhline(0.5, color="black", ls=":", lw=1, label="guessing")
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xscale("symlog", linthresh=0.03, linscale=0.35)
    ax.set_xticks([-3, -1, -0.3, -0.1, 0, 0.1, 0.3, 1, 3], ["-3", "-1", "-0.3", "-0.1", "0", "0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    ax.set(xlabel="factor at position 32 (1 = untouched, -1 = turned around)", ylabel="accuracy after position 32", ylim=(-0.04, 1.05), title="The sign decides, the size protects")
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 0.08))
    plt.tight_layout()
    plt.show()


def plot_groups(by_group: dict[int, tuple[list[float], list[float]]]) -> None:
    """One panel per seed: accuracy if the k most damaging channels are turned around, and if all the others are."""
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.0), sharex=True, sharey=True, layout="constrained")
    for ax, (seed, (top, rest)) in zip(axes.flat, by_group.items()):
        ax.plot(top, "-o", color=ORANGE, lw=2, label="the first k channels turned around")
        ax.plot(rest, "-s", color=BLUE, lw=2, label="all the others turned around")
        ax.axhline(0.5, color=GREY, ls=":", lw=1.2, label="guessing")
        ax.set(title=f"seed {seed}", ylim=(-0.04, 1.05), xticks=range(len(top)))
    for ax in axes[-1]:
        ax.set_xlabel("k, out of 64 channels")
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy after the edit")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    plt.show()


def _binned(curve: Tensor, width: int) -> tuple[np.ndarray, np.ndarray]:
    values = curve[: len(curve) // width * width].reshape(-1, width).mean(1).numpy()
    return np.arange(len(values)) * width + (width + 1) / 2, values


def plot_against_rule(results: dict[str, dict[str, dict[int, Tensor]]], rules: dict[str, Tensor], train_length: int, width: int = 8) -> None:
    """One panel per task: accuracy along the string for every model, next to the rule that sees only the last tokens."""
    fig, axes = plt.subplots(1, len(results), figsize=(5.8 * len(results), 3.8), sharey=True)
    for ax, (task, kinds) in zip(axes, results.items()):
        for kind, seeds in kinds.items():
            for i, curve in enumerate(seeds.values()):
                ax.plot(*_binned(curve, width), color=KIND_COLORS[kind], lw=1.4, alpha=0.6, label=kind if i == 0 else None)
        ax.plot(*_binned(rules[task], width), color="black", lw=2.4, label="rule on the last 4 tokens")
        ax.axvline(train_length, color="black", lw=0.8)
        ax.set(title=task, xlabel="number of tokens read", ylim=(0, 1.04))
    axes[0].set_ylabel(f"accuracy (averaged over {width} positions)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.show()


def plot_healing(curves: dict[str, tuple[Tensor, str]], position: int) -> None:
    """Accuracy along the string for models that receive another string's memory after one token."""
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    for name, (curve, color) in curves.items():
        ax.plot(np.arange(len(curve)) - position, curve.numpy(), color=color, lw=1.8, label=name)
    ax.axvline(0, color="black", lw=0.8)
    ax.axhline(0.5, color=GREY, ls="--", lw=1.2, label="guessing the parity")
    ax.text(0.8, 0.03, "memory swapped", fontsize=8)
    ax.set(xlabel="tokens since the swap", ylabel="share of strings answered right", ylim=(0, 1.04), title="What if the memory belongs to another string?")
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.08))
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(values: dict[str, float], title: str) -> None:
    """One bar per quiz run."""
    fig, ax = plt.subplots(figsize=(8.0, 0.29 * len(values) + 1.0))
    names = list(values)[::-1]
    bars = ax.barh(names, [values[name] for name in names], color=BLUE)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set(title=title, xlabel="share of answers", xlim=(0, 1.1))
    plt.tight_layout()
    plt.show()
