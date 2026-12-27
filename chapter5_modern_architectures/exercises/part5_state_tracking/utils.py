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
    ax.set(xlabel="factor at position 32 (1 = untouched, -1 = turned around)", ylabel="accuracy after position 32", ylim=(-0.04, 1.05), title=f"{next(iter(accuracies)).capitalize()} multiplied at one token")
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 0.08))
    plt.tight_layout()
    plt.show()


def plot_groups(by_group: dict[int, tuple[list[float], list[float]]], num_channels: int = 64) -> None:
    """One panel per seed: how many answers change if the first k channels are turned around, and if all the others are."""
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.0), sharex=True, sharey=True, layout="constrained")
    for ax, (seed, (first, others)) in zip(axes.flat, by_group.items()):
        ks = list(range(len(first)))
        ax.plot(ks, first, "-o", color=ORANGE, lw=2, label="the first k channels turned around")
        ax.plot(ks, others, "-s", color=BLUE, lw=2, label="all the others turned around")
        ax.plot(ks, [k / num_channels for k in ks], color=GREY, ls=":", lw=1.6, label="k random channels, if a single one decided everything")
        ax.set(title=f"seed {seed}", ylim=(-0.04, 1.05), xticks=ks)
    for ax in axes[-1]:
        ax.set_xlabel(f"k, out of {num_channels} channels")
    for ax in axes[:, 0]:
        ax.set_ylabel("answers that change")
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


def plot_widths(by_width: dict[str, dict[int, float]], models: dict[str, float]) -> None:
    """Accuracy of the rules against the number of tokens they see, with a line for every model."""
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    for (name, values), color, marker in zip(by_width.items(), ("black", GREY), ("o", "s")):
        ax.plot(list(values), list(values.values()), color=color, marker=marker, lw=2, ms=5, label=name)
    right = max(max(values) for values in by_width.values())
    for name, value in models.items():
        ax.axhline(value, color=BLUE, lw=1.3, alpha=0.8)
        ax.text(right + 0.4, value, name, color=BLUE, fontsize=9, va="center")
    ax.set(xlabel="tokens that the rule sees", ylabel="accuracy on tokens 81-96", xticks=sorted({w for values in by_width.values() for w in values}), ylim=(0.45, 1.03), xlim=(1.5, right))
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    plt.tight_layout()
    plt.show()


def plot_pasts(by_model: dict[str, list[Tensor]]) -> None:
    """After a swap of memories: how often the answers fit the string's own past, and how often the stranger's."""
    fig, axes = plt.subplots(1, len(by_model), figsize=(10.5, 4.0), sharey=True, layout="constrained")
    for ax, (name, (own, stranger)) in zip(axes, by_model.items()):
        ax.plot(stranger, color=ORANGE, lw=2.4, label="fits the stranger's past")
        ax.plot(own, color=BLUE, lw=2.4, label="fits the string's own past")
        ax.set(title=name, xlabel="tokens since the swap", ylim=(-0.04, 1.05), xlim=(0, len(own) - 1))
    axes[0].set_ylabel("share of the answers")
    axes[0].legend(frameon=False, loc="center right")
    fig.suptitle("Whose past does the model answer for?")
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
