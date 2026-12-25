"""Reproduce the W09 training figure from actual validation checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from research_track.blocks.B02.shortcut import measure_rec
from research_track.labs import badge


def checkpoint_curves() -> dict[tuple[int, float], list[dict]]:
    return {
        (seed, rate): measure_rec(badge.initialize(seed), rate, 19)
        for seed in (3, 11)
        for rate in (0.5, 0.9)
    }


def save_plot(output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (gap_ax, flip_ax) = plt.subplots(2, 1, figsize=(7.8, 6), sharex=True, layout="constrained")
    fig.suptitle("How the badge changes the answer during training", fontsize=15, weight="bold")
    _, validation, _ = badge.splits()
    swap_count = 2 * len(validation)
    for (seed, rate), rows in checkpoint_curves().items():
        steps = [row["step"] for row in rows]
        flips = [100 * row["flips"] / swap_count for row in rows]
        style = {
            "label": f"Seed {seed} · {rate:.0%} agreement",
            "color": "#0063a5" if seed == 3 else "#ac4b00",
            "marker": "o" if seed == 3 else "s",
            "linestyle": "-" if rate == 0.9 else "--",
            "markersize": 4,
        }
        gap_ax.plot(steps, [row["cue_gap"] for row in rows], **style)
        flip_ax.plot(steps, flips, **style)
        if seed == 3 and rate == 0.9:
            for step, offset in [(30, (8, -16)), (350, (-24, 10))]:
                percent = flips[steps.index(step)]
                flip_ax.annotate(
                    f"{percent:.0f}%",
                    (step, percent),
                    xytext=offset,
                    textcoords="offset points",
                    color="#0063a5",
                    weight="bold",
                )
    gap_ax.axhline(0, color="#888888", linewidth=0.8, zorder=0)
    gap_ax.set_ylabel("Mean cue gap (logits)")
    gap_ax.legend(loc="upper right", ncols=2, fontsize=8)
    flip_ax.set(xlabel="REC training step", ylabel="Badge swaps that flip the answer (%)")
    flip_ax.set_ylim(-3, 105)
    flip_ax.set_xticks([0, 30, 90, 175, 350])
    for axis in (gap_ax, flip_ax):
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("w09_training.png"))
    save_plot(parser.parse_args().output)


if __name__ == "__main__":
    main()
