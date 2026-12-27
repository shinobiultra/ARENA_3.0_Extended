"""Drawing helpers for the pixel world and its rollout comparisons."""

import matplotlib.pyplot as plt
import numpy as np


COLORS = ("#7755a6", "#008377", "#be5e13", "#666a73", "#bf3952", "#2e69a9")


def filmstrip(frames, actions):
    """Show the same sampled times for every model, with action labels above."""
    times = (0, 1, 3, 5, 8, 10, 12, 15)
    fig, axes = plt.subplots(len(frames), len(times), figsize=(11, 5), layout="constrained")
    fig.suptitle("One image, one action trace, three imagined futures")
    for row, (name, images) in enumerate(frames.items()):
        for col, step in enumerate(times):
            ax = axes[row, col]
            ax.imshow(images[step].moveaxis(0, -1), interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if row == 0:
                move = f" · {actions[step - 1]}" if step else ""
                ax.set_title(f"t={step}{move}", fontsize=9)
            if col == 0:
                ax.set_ylabel(name, fontsize=9, rotation=0, ha="right", va="center")
    return fig


def signature(error_curves, return_rows):
    """Draw matched position forecasts and plan returns side by side."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for i, (name, errors) in enumerate(error_curves.items()):
        left.plot(np.arange(1, len(errors) + 1), errors, label=name, color=COLORS[i],
                  linestyle="--" if name in {"Copy first frame", "Mode-trained RSSM", "TRAIN lookup"} else "-")
    left.set(title="Position error on new action orders", xlabel="Actions imagined",
             ylabel="Mean Manhattan error (cells)", xlim=(1, 15))
    left.legend(frameon=False)
    names = list(return_rows)
    imagined = [row["imagined"] for row in return_rows.values()]
    real = [row["real"] for row in return_rows.values()]
    positions = np.arange(len(names))
    right.bar(positions - 0.18, imagined, width=0.36, label="Planner score", color="#6f59a4")
    right.bar(positions + 0.18, real, width=0.36, label="True replay", color="#159287")
    for i, row in enumerate(return_rows.values()):
        if row["flagged"]:
            right.annotate("flagged", (i - 0.18, row["imagined"]), xytext=(0, 4),
                           textcoords="offset points", ha="center", fontsize=9)
    right.set(title="Best plans from the same start", ylabel="Discounted return",
              xticks=positions, xticklabels=names)
    right.tick_params(axis="x", labelrotation=15)
    right.legend(frameon=False)
    right.margins(y=0.18)
    return fig


def quiz_results(values, ranking, edges, ceiling):
    """Plot interval answers against their edges and the ranking on its own scale."""
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.8), layout="constrained")
    fig.suptitle("Held-out prediction runs")
    labels = {"Q1": "Error (cells)", "Q3": "Error (cells)", "Q4": "Error (cells)", "Q5": "Flagged share"}
    for index, ax in enumerate(axes, start=1):
        key = f"Q{index}"
        if index == 2:
            ax.bar(range(len(ranking)), list(ranking.values()), color=COLORS[:len(ranking)])
            ax.set(xticks=range(len(ranking)), xticklabels=list(ranking), ylim=(0, 1), ylabel="Success rate", title=key)
            ax.axhline(ceiling, color="#666a73", linestyle="--", linewidth=1)
            continue
        ax.set(title=key, xlabel=labels[key], yticks=[], ylim=(-1, 1))
        for edge in edges[key]:
            ax.axvline(edge, color="#9196a0", linestyle="--", linewidth=1)
        ax.scatter(values[key], np.zeros(len(values[key])), color="#008377", zorder=4)
        ax.set_xlim(left=0)
        if key == "Q5":
            ax.set_xlim(0, 1.02)
    return fig
