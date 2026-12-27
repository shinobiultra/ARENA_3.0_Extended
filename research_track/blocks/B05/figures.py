"""Draw one figure per week. Run as a script, it redraws every PNG from the saved results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, EMPTY = "#1f2328", "#59636e", "#d9dee3", "#eef1f4"
SENTENCES = {"paper": "The paper's sentence", "new": "A new sentence", "third": "A third sentence"}


def result(week: str) -> dict:
    return json.loads((HERE / "results" / f"{week}.json").read_text(encoding="utf-8"))


def style(axis, grid: str = "x") -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, colors=MUTED, labelsize=10)
    axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def titled(figure, title: str):
    figure.suptitle(title, x=0.012, ha="left", fontsize=13, fontweight="bold", color=INK)
    return figure


def signed(value: float) -> str:
    return "0.00" if abs(value) < 0.005 else f"{value:+.2f}".replace("-", "\N{MINUS SIGN}")


def w21(data: dict):
    rows = data["donors"]
    gap = data["clean"] - data["damaged"]
    figure, axis = plt.subplots(figsize=(8.4, 4.5), layout="constrained")
    labels = []
    for y, (name, row) in enumerate(rows.items()):
        low, high = row["interval"]
        axis.barh(y, row["shift"], height=0.55, color=BLUE)
        axis.plot([low, high], [y, y], color=INK, linewidth=1.4)
        # Step over the reference line when the bar ends close to it.
        edge = gap if gap - 0.5 < high < gap else high
        axis.text(edge + 0.06, y, signed(row["shift"]), va="center", color=INK)
        labels.append(name[0].upper() + name[1:])
    control = data["other heads"]
    axis.barh(len(rows), control["mean shift"], height=0.55, color=MUTED)
    axis.text(
        control["mean shift"] + 0.06,
        len(rows),
        f"{signed(control['mean shift'])} on average, {signed(control['largest shift'])} at most",
        va="center",
        color=INK,
    )
    labels.append(f"Full donor, {control['sets']} sets of other heads")
    axis.axvline(gap, color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
    axis.text(gap + 0.05, -0.62, "undamaged\nprompt", color=MUTED, fontsize=9, va="top")
    axis.set_yticks(range(len(labels)), labels, color=INK)
    axis.set_ylim(len(labels) - 0.5, -0.7)
    lowest = min(control["mean shift"], *(row["interval"][0] for row in rows.values()))
    axis.set_xlim(min(0, 1.1 * lowest), max(gap + 0.65, control["mean shift"] + 1.9))
    axis.set_xlabel("Shift toward the right name (logits)", color=MUTED)
    style(axis)
    return titled(figure, "How far each donor moves the damaged prompt")


def w22(data: dict):
    circuits = sorted(data["circuits"], key=lambda row: (row["new"], row["kept"]))
    count = {head: sum(head in row["kept"] for row in circuits) for head in data["heads"]}
    heads = sorted(count, key=count.__getitem__, reverse=True)
    figure, (top, *below) = plt.subplots(
        3, 1, figsize=(8.4, 7.4), sharex=True, height_ratios=(3, 1.2, 1.7), layout="constrained"
    )
    for x, row in enumerate(circuits):
        for y, head in enumerate(heads):
            color = BLUE if head in row["kept"] else EMPTY
            top.add_patch(plt.Rectangle((x - 0.42, y - 0.42), 0.84, 0.84, color=color, lw=0))
    top.set_xlim(-0.6, len(circuits) - 0.4)
    top.set_ylim(len(heads) - 0.4, -0.6)
    top.set_yticks(range(len(heads)), heads)
    top.set_ylabel("Head (layer.head)", color=MUTED)
    style(top)
    top.grid(False)
    top.spines["bottom"].set_visible(False)
    for axis, name in zip(below, ("paper", "new"), strict=True):
        axis.axhline(80, color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
        for half, color, marker, label in (
            (0, ORANGE, "^", "the first name repeats"),
            (1, AQUA, "v", "the second name repeats"),
        ):
            shares = [100 * row["halves"][name][half] for row in circuits]
            axis.plot(range(len(shares)), shares, marker, color=color, markersize=6, label=label)
        low, high = axis.get_ylim()
        axis.set_ylim(min(0, low), max(120, high))
        axis.set_title(SENTENCES[name], loc="left", fontsize=10.5, color=INK)
        axis.set_ylabel("Margin kept (%)", color=MUTED)
        axis.set_xticks([])
        style(axis, "y")
    below[-1].set_xlabel(
        f"{len(circuits)} pruning orders, sorted by the margin kept in the new sentence",
        color=MUTED,
    )
    figure.legend(
        *below[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
        labelcolor=INK,
    )
    return titled(
        figure, f"{len(circuits)} pruning orders leave {data['distinct']} different circuits"
    )


def w23(data: dict):
    names = {
        "whole layer": "Whole layer",
        "silent": "Silent direction",
        "active": "Active direction",
        "mixed": "Half silent, half active",
    }
    figure, axes = plt.subplots(
        1, 2, figsize=(8.4, 2.9), sharey=True, sharex=True, layout="constrained"
    )
    ends = [data[key]["edits"][name]["interval"] for key in ("paper", "new") for name in names]
    lows, highs = zip(*ends)
    titles = {"paper": SENTENCES["paper"], "new": "A new sentence, with the paper's direction"}
    for axis, (key, title) in zip(axes, titles.items()):
        for y, name in enumerate(names):
            row = data[key]["edits"][name]
            shift = row["shift"]
            axis.barh(y, shift, height=0.55, color=ORANGE if name == "mixed" else BLUE)
            axis.plot(row["interval"], [y, y], color=INK, linewidth=1.4)
            edge = max(row["interval"][1], 0) + 0.04
            axis.text(edge, y, signed(shift), va="center", color=INK)
        axis.axvline(0, color=MUTED, linewidth=1)
        axis.set_title(title, loc="left", fontsize=10.5, color=INK)
        axis.set_xlim(1.1 * min(0, *lows), 0.4 + max(0, *highs))
        axis.set_xlabel("Margin shift (logits)", color=MUTED)
        style(axis)
    axes[0].set_yticks(range(len(names)), names.values(), color=INK)
    axes[0].set_ylim(len(names) - 0.5, -0.5)
    return titled(figure, "What each patch in one MLP layer does")


def w24(data: dict, together: bool = False):
    """The four heads one at a time. The second question adds the row with all of them."""
    heads = ["7.3", "7.9", "8.6", "8.10", *(["the four together"] if together else [])]
    series = (
        ("attention frozen", MUTED, "attention frozen"),
        ("forecast", BLUE, "gradient forecast"),
        ("original model", ORANGE, "original model"),
    )
    figure, axes = plt.subplots(
        1, 3, figsize=(8.4, 2.2 + 0.2 * len(heads)), sharey=True, sharex=True, layout="constrained"
    )
    for axis, (key, title) in zip(axes, SENTENCES.items()):
        for y, head in enumerate(heads):
            row = data[key]["edges"][head]
            axis.plot(row["interval"], [y, y], color=ORANGE, linewidth=1.6)
            for name, color, label in series:
                axis.plot(
                    row[name], y, "o", color=color, markersize=8, markeredgecolor="white",
                    label=label if y == 0 else None,
                )  # fmt: skip
        axis.set_title(title, loc="left", fontsize=10.5, color=INK)
        axis.set_xlabel("Margin shift (logits)", color=MUTED)
        style(axis)
    axes[0].set_yticks(
        range(len(heads)),
        ["All four" if head == "the four together" else f"Head {head}" for head in heads],
        color=INK,
    )
    axes[0].set_ylim(len(heads) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=3,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )
    return titled(figure, "Edges into head 9.9's query, forecast and measured")


def w24_together(data: dict):
    return w24(data, together=True)


def w25(data: dict):
    methods = data["methods"]
    groups = list(methods["patch"])
    series = (("patch", MUTED), ("plain edit", ORANGE), ("careful edit", BLUE))
    figure, axis = plt.subplots(figsize=(8.4, 5.2), layout="constrained")
    for offset, (name, color) in zip((-0.22, 0, 0.22), series):
        for y, group in enumerate(groups):
            values = methods[name][group]["margin shift"]
            axis.plot(
                values, [y + offset] * len(values), "o", color=color, markersize=8,
                markeredgecolor="white", label=name.capitalize() if y == 0 else None,
            )  # fmt: skip
    axis.axvline(0, color=MUTED, linewidth=1)
    axis.set_yticks(range(len(groups)), [g[0].upper() + g[1:] for g in groups], color=INK)
    axis.set_ylim(len(groups) - 0.5, -0.5)
    axis.set_xlabel("Shift toward Rome over Paris (logits), one dot per prompt", color=MUTED)
    axis.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK)
    style(axis)
    return titled(figure, "What each change does, on the edited prompt and elsewhere")


DRAW = {"W21": w21, "W22": w22, "W23": w23, "W24": w24, "W24_together": w24_together, "W25": w25}

if __name__ == "__main__":
    plt.switch_backend("Agg")
    for week, draw in DRAW.items():
        draw(result(week[:3])).savefig(HERE / "figures" / f"{week}.png", dpi=150, facecolor="white")
