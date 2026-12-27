"""What the five weeks of this block share: colours, intervals, saved results and the command line."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, EMPTY = "#1f2328", "#59636e", "#d9dee3", "#eef1f4"


# Uncertainty


def interval(groups: Sequence[Tensor] | Tensor, seed: int = 0, draws: int = 2000) -> list[float]:
    """A 95% bootstrap interval for a mean. Each group (a question, a map, a story) is one unit."""
    totals = torch.tensor([float(sum(group)) for group in groups], dtype=torch.float64)
    counts = torch.tensor([float(len(group)) for group in groups], dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    picks = torch.randint(len(totals), (draws, len(totals)), generator=generator)
    means = totals[picks].sum(1) / counts[picks].sum(1).clamp(min=1)
    return means.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


# Results and figures


def readable(value):
    """Round every number in a result to four decimals. A mean of nothing (nan) becomes None."""
    if isinstance(value, dict):
        return {str(key): readable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [readable(item) for item in value]
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 4)
    return value


def saved(week: str) -> dict:
    return json.loads((HERE / "results" / f"{week}.json").read_text(encoding="utf-8"))


def style(axis, grid: str = "y") -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(length=0, colors=MUTED, labelsize=10)
    axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def titled(figure: Figure, title: str) -> Figure:
    figure.suptitle(title, x=0.012, ha="left", fontsize=13, fontweight="bold", color=INK)
    return figure


def grid(axis, values: Sequence[Sequence[float]], rows: Sequence[str], columns: Sequence) -> None:
    """A table of shares from 0 to 1. The darker the cell, the higher the share."""
    values = [[float("nan") if v is None else v for v in row] for row in values]
    axis.imshow(torch.tensor(values), cmap="Blues", vmin=0, vmax=1.15, aspect="auto")
    for y, row in enumerate(values):
        for x, value in enumerate(row):
            if not math.isnan(value) and value >= 0.005:
                color = "white" if value > 0.6 else INK
                text = f"{100 * value:.0f}"
                axis.text(x, y, text, ha="center", va="center", color=color, fontsize=8)
    axis.set_xticks(range(len(columns)), columns)
    axis.set_yticks(range(len(rows)), rows)
    axis.tick_params(length=0, colors=INK, labelsize=9)
    axis.spines[:].set_visible(False)
    axis.set_xticks([x - 0.5 for x in range(1, len(columns))], minor=True)
    axis.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    axis.grid(which="minor", color="white", linewidth=1.5)
    axis.tick_params(which="minor", length=0)


@dataclass(frozen=True)
class Study:
    """A week's second experiment, with a table and perhaps a figure of its own."""

    name: str
    run: Callable[..., dict]
    summary: Callable[[dict], str]
    draw: Callable[[dict], Figure] | None = None


def command(
    week: str,
    experiment: Callable[[], dict],
    summary: Callable[[dict], str],
    details: Callable[[dict], str],
    draw: Callable[[dict], Figure],
    second: Study | None = None,
    also: dict[str, Callable[[], dict]] | None = None,
    more: dict[str, Callable[[dict], Figure]] | None = None,
    live: Callable[[], None] | None = None,
) -> None:
    """Print one experiment. With --second, print the week's second experiment instead.

    With --save, run everything and update the week's result file and figures. `also` holds the
    smaller studies that the guide quotes, such as the planted mistake. They run only with --save.
    `more` holds extra figures. `live` runs the language model itself.
    """
    parser = argparse.ArgumentParser(description=experiment.__doc__)
    parser.add_argument("--saved", action="store_true", help="show the saved result, run nothing")
    parser.add_argument("--details", action="store_true", help="print the smaller tables too")
    if second:
        parser.add_argument("--second", action="store_true", help="the week's second experiment")
    if live:
        parser.add_argument("--live", action="store_true", help="let the language model read a run")
    parser.add_argument("--save", action="store_true", help="update the saved result and figures")
    options = parser.parse_args()
    if live and options.live:
        live()
        return
    if second and options.second and not options.save:
        result = saved(week)[second.name] if options.saved else readable(second.run())
        print(second.summary(result))
        return
    result = saved(week) if options.saved else readable(experiment())
    print(summary(result))
    if options.details or options.save:
        print(f"\n{details(result)}")
    if not options.save:
        return
    if not options.saved:
        studies = ({second.name: second.run} if second else {}) | (also or {})
        for name, study in studies.items():
            result[name] = readable(study())
            print(f"\n{name}: {json.dumps(result[name])}", flush=True)
        text = json.dumps(result, indent=1) + "\n"
        (HERE / "results" / f"{week}.json").write_text(text, encoding="utf-8")
    plt.switch_backend("Agg")
    pictures = {week: draw(saved(week))}
    if second and second.draw:
        pictures[f"{week}_{second.name.replace(' ', '_')}"] = second.draw(saved(week)[second.name])
    for name, picture in (more or {}).items():
        pictures[name] = picture(saved(week))
    for name, figure in pictures.items():
        figure.savefig(HERE / "figures" / f"{name}.png", dpi=150, facecolor="white")
