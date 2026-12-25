"""The toy model's scoring rule and the plotting helpers for 16.1. The method code is all in the notebook."""

from collections.abc import Iterable, Mapping

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

PLAYER_NAMES = ("input", "memory", "router", "readout")

INK = "#2B2F36"
MUTED = "#6B7280"
HURTS = "#C93A3A"
HELPS = "#257DE0"
RANDOM = "#6B7280"
BALANCED = "#F47230"
SIGNED = LinearSegmentedColormap.from_list("hurts_helps", [HURTS, "#EFEFEF", HELPS])


def toy_model_score(active: Iterable[int]) -> float:
    """The toy model's score when only the components in `active` are switched on.

    0 = input encoder, 1 = memory, 2 = router, 3 = readout. You'll work out this rule from the scores alone in
    Part 3, so don't read the body before then.
    """
    on = set(active)
    has_input, has_memory, has_router, has_readout = (player in on for player in range(4))
    score = 0.3
    score += 0.8 * has_input - 0.2 * has_memory + 0.4 * has_router + 0.1 * has_readout
    score += 1.2 * (has_input and has_memory)
    score -= 0.6 * (has_memory and has_router)
    score += 0.9 * (has_router and has_readout)
    score += 1.5 * (has_input and has_memory and has_router)
    return score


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


def names_of(coalition: Iterable[int]) -> str:
    """The component names in a coalition, e.g. "input + router"."""
    return " + ".join(PLAYER_NAMES[player] for player in sorted(coalition)) or "nobody"


def signed(value: float, digits: int = 1) -> str:
    """A number with its sign ("+1.9", "-0.2"), writing rounding-error zeros as "0.0"."""
    rounded = round(float(value), digits)
    return f"{rounded:+.{digits}f}" if rounded != 0 else f"{0:.{digits}f}"


def draw_context_heatmap(
    ax: plt.Axes,
    effects: Mapping[frozenset[int], float],
    player: int,
    limit: float,
    title: str,
    mark_corners: bool = False,
) -> None:
    """One player's effect in its 8 contexts: a row for the first other component, columns for the other two."""
    first, second, third = [other for other in range(4) if other != player]
    columns = [(0, 0), (0, 1), (1, 0), (1, 1)]
    grid = np.zeros((2, 4))
    for row in (0, 1):
        for column, (second_on, third_on) in enumerate(columns):
            switches = ((first, row), (second, second_on), (third, third_on))
            grid[row, column] = effects[frozenset(other for other, is_on in switches if is_on)]
    ax.imshow(grid, cmap=SIGNED, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for row in (0, 1):
        for column in range(4):
            value = grid[row, column]
            color = "white" if abs(value) > 0.62 * limit else INK
            ax.text(column, row, signed(value), ha="center", va="center", fontsize=12, fontweight="bold", color=color)
    ax.set_xticks(np.arange(-0.5, 4), minor=True)
    ax.set_yticks(np.arange(-0.5, 2), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="both", length=0)
    switch = ("off", "on")
    labels = [f"{PLAYER_NAMES[second]} {switch[a]}\n{PLAYER_NAMES[third]} {switch[b]}" for a, b in columns]
    ax.set_xticks(range(4), labels, fontsize=8.5)
    ax.set_yticks([0, 1], [f"{PLAYER_NAMES[first]}\n{state}" for state in switch], fontsize=9.5)
    ax.spines[:].set_visible(False)
    ax.set_title(title)
    if mark_corners:
        for column, row, text in ((0, 0, "nobody else on"), (3, 1, "everyone else on")):
            ax.add_patch(plt.Rectangle((column - 0.44, row - 0.44), 0.88, 0.88, fill=False, edgecolor=INK, linewidth=1.8))
            color = "white" if abs(grid[row, column]) > 0.62 * limit else INK
            ax.text(column, row + 0.33, text, ha="center", va="center", fontsize=7.5, color=color)


def plot_context_heatmap(effects: Mapping[frozenset[int], float], player: int) -> plt.Figure:
    """The effect of switching `player` on, in each of the 8 on/off settings of the other three components."""
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    limit = max(abs(value) for value in effects.values()) or 1.0
    title = f"What switching the {PLAYER_NAMES[player]} on does to the score"
    draw_context_heatmap(ax, effects, player, limit, title)
    fig.tight_layout()
    return fig


def plot_three_answers(
    effects: Mapping[frozenset[int], float],
    answers: Mapping[str, float],
    control_effects: Mapping[frozenset[int], float],
    control_answers: Mapping[str, float],
    weights: Mapping[frozenset[int], float],
    player: int = 1,
) -> plt.Figure:
    """The signature figure: one component's 8 effects as a heatmap, and the three summaries of them on one axis.

    `answers` maps the three questions ("on its own", "fair share", "ablated") to numbers. Dots on the right have an
    area proportional to the context's Shapley weight. The control is the same model without its interactions.
    """
    fig = plt.figure(figsize=(13.2, 5.6))
    layout = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.12], hspace=0.62, wspace=0.2)
    limit = max(abs(value) for value in [*effects.values(), *control_effects.values()]) or 1.0
    name = PLAYER_NAMES[player]
    rows = (
        (effects, answers, f"The {name}'s effect in each of its 8 contexts", "Three summaries of those 8 effects"),
        (control_effects, control_answers, "Control: the same model without interactions", "Control: the same three summaries"),
    )
    everything = [*effects.values(), *answers.values(), *control_effects.values(), *control_answers.values()]
    pad = 0.18 * (max(everything) - min(everything) or 1.0)
    span = (min(0, *everything) - pad, max(0, *everything) + pad)
    for i, (row_effects, row_answers, heat_title, line_title) in enumerate(rows):
        draw_context_heatmap(fig.add_subplot(layout[i, 0]), row_effects, player, limit, heat_title, mark_corners=True)
        ax = fig.add_subplot(layout[i, 1])
        ax.axvspan(span[0], 0, color=HURTS, alpha=0.07, linewidth=0)
        ax.axvspan(0, span[1], color=HELPS, alpha=0.07, linewidth=0)
        ax.axvline(0, color=MUTED, linewidth=1)
        stacked: dict[float, int] = {}
        for context, value in row_effects.items():
            level = stacked[round(value, 6)] = stacked.get(round(value, 6), 0) + 1
            color = HELPS if value > 0 else HURTS
            ax.scatter(value, 0.09 + 0.17 * (level - 1), s=700 * weights[context], color=color, edgecolor="white", zorder=3)
        groups: dict[float, list[str]] = {}
        for question, value in row_answers.items():
            groups.setdefault(round(value, 6), []).append(question)
        for value, questions in groups.items():
            ax.plot([value, value], [0, 1.56], color=INK, linewidth=1.6, zorder=2)
            text = " = ".join(questions) + f"\n{signed(value)}"
            side = "center" if len(questions) == 1 else "left"
            ax.text(value, 1.6, text, ha=side, va="bottom", fontsize=9.5, fontweight="bold")
        ax.text(span[0] + 0.02 * (span[1] - span[0]), 1.2, "hurts", color=HURTS, fontsize=9)
        ax.text(span[1] - 0.02 * (span[1] - span[0]), 1.2, "helps", color=HELPS, fontsize=9, ha="right")
        ax.set_xlim(*span)
        ax.set_ylim(0, 2.45)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(line_title)
        ax.set_xlabel(f"change in score when the {name} is switched on (dot area: Shapley weight of the context)", fontsize=8.5)
    return fig


def plot_knock_outs(cases: Mapping[str, Mapping[frozenset[int], float]], player: int = 1) -> plt.Figure:
    """The same component's context heatmap after each knock-out, one panel per case, all on one color scale."""
    limit = max(abs(value) for effects in cases.values() for value in effects.values())
    rows = (len(cases) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(13.0, 2.75 * rows), squeeze=False)
    for ax in axes.flat[len(cases) :]:
        ax.set_visible(False)
    for ax, (title, effects) in zip(axes.flat, cases.items()):
        draw_context_heatmap(ax, effects, player, limit, title)
    fig.tight_layout(h_pad=1.6, w_pad=2.0)
    return fig


def plot_sampling_errors(
    counts: list[int],
    panels: Mapping[str, Mapping[int, t.Tensor]],
    chosen: Mapping[str, Mapping[str, tuple[int, float]]],
) -> plt.Figure:
    """Error against the number of orderings: random sets (median, 10-90% band) and the chosen sets as stars.

    `panels[title][count]` holds the errors of many random sets of `count` orderings.
    `chosen[title][label]` is one (count, error) point.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(12.6, 4.2), sharey=True, squeeze=False)
    for ax, (title, errors) in zip(axes[0], panels.items()):
        quantiles = np.array([np.quantile(errors[count].numpy(), [0.1, 0.5, 0.9]) for count in counts])
        ax.fill_between(counts, quantiles[:, 0], quantiles[:, 2], color=RANDOM, alpha=0.18, linewidth=0, label="random sets, 10-90%")
        ax.plot(counts, quantiles[:, 1], color=RANDOM, marker="o", linewidth=2, label="random sets, median")
        for (label, (count, error)), color in zip(chosen[title].items(), (BALANCED, HELPS)):
            ax.scatter(count, error, marker="*", s=230, color=color, edgecolor="white", zorder=4, label=label)
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(counts)
        ax.set_xlabel("number of orderings averaged (all: 24)")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[0, 0].set_ylabel("largest error of any component's credit")
    fig.tight_layout()
    return fig


def plot_quiz_runs(panels: Mapping[str, Mapping[str, float]], ylabels: list[str]) -> plt.Figure:
    """One panel per quiz question. The first bar of a panel is the lesson's own run, unless its name starts with "*"."""
    fig, axes = plt.subplots(1, len(panels), figsize=(15.5, 3.9))
    for ax, (title, data), ylabel in zip(axes, panels.items(), ylabels, strict=True):
        colors = [BALANCED if name.startswith("*") else RANDOM for name in data]
        ax.bar(range(len(data)), data.values(), color=colors, width=0.62)
        for x, value in enumerate(data.values()):
            ax.annotate(
                f"{value:.3g}", (x, value), xytext=(0, 3 if value >= 0 else -11), textcoords="offset points",
                ha="center", fontsize=8.5,
            )
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(range(len(data)), [name.lstrip("*") for name in data], rotation=25, ha="right", fontsize=8.5)
        ax.margins(y=0.14)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9)
    fig.tight_layout()
    return fig
