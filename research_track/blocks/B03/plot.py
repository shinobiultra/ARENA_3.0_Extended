"""Reproduce the W12 dictionary arrows from the actual fitted columns."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_track.blocks.B03 import geometry


def dictionary_rows() -> list[dict]:
    return geometry.experiment(seed=3, shift=2.6, edit=10)["W12"]["second_feature_cost_4"]


def save_plot(output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = dictionary_rows()
    fig, axes = plt.subplots(
        1, 3, figsize=(10, 4.45), layout="constrained", sharex=True, sharey=True
    )
    colors = ("#0063a5", "#b74700", "#34734b", "#73459a", "#565d68")
    titles = ("Never meet", "Meet at chance", "Always meet when active")
    fig.suptitle("Learned feature directions as overlap changes", fontsize=15, weight="bold")
    bound = max(
        abs(value) for row in rows for arrow in row["dictionary_columns"] for value in arrow
    )
    radius = max(1.05, 1.1 * bound)
    for axis, title, row in zip(axes, titles, rows, strict=True):
        axis.set_title(f"{title}\n{row['joint']:.2%} joint probability", fontsize=10)
        axis.axhline(0, color="#aeb6bf", linewidth=0.8)
        axis.axvline(0, color="#aeb6bf", linewidth=0.8)
        # Draw F2 first with a wider stroke so nearly parallel F1 and F2 both show.
        columns = row["dictionary_columns"]
        for s in (1, 4, 3, 2, 0):
            x, y = columns[s]
            axis.annotate(
                "",
                (x, y),
                (0, 0),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": colors[s],
                    "linewidth": 3.4 if s == 1 else 1.6,
                    "mutation_scale": 14 if s == 1 else 12,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )
        axis.set(
            aspect="equal",
            xlim=(-radius, radius),
            ylim=(-radius, radius),
            xticks=[-1, 0, 1],
            yticks=[-1, 0, 1],
        )
    axes[0].set_ylabel("Code coordinate 2")
    axes[1].set_xlabel("Code coordinate 1", labelpad=5)
    # Place the legend outside the panels without relying on backend-specific padding.
    fig.legend(
        handles=[
            Line2D([0], [0], color=color, lw=2, label=f"Feature {i + 1}")
            for i, color in enumerate(colors)
        ],
        loc="outside lower center",
        ncols=5,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("w12_dictionary.png")
    )
    save_plot(parser.parse_args().output)


if __name__ == "__main__":
    main()
