"""Statistics, saved results and figures that the five weeks share."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from inspect import signature
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, EMPTY = "#1f2328", "#59636e", "#d9dee3", "#eef1f4"


def auroc(doubt: Tensor, wrong: Tensor) -> float:
    """Pick one wrong and one right total. How often does the wrong one have more doubt?

    Ties count half, so a score that says nothing gets 0.5.
    """
    good = doubt[~wrong].sort().values
    bad = doubt[wrong].contiguous()
    below, up_to = (torch.searchsorted(good, bad, right=side) for side in (False, True))
    return ((below + up_to).double().mean() / 2 / len(good)).item()


def interval(values: Tensor, seed: int = 0, draws: int = 4000) -> list[float]:
    """A 95% bootstrap interval for a mean over independent items."""
    generator = torch.Generator().manual_seed(seed)
    picks = torch.randint(len(values), (draws, len(values)), generator=generator)
    return values.float()[picks].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()


# Results and figures


def readable(value):
    if isinstance(value, dict):
        return {key: readable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [readable(item) for item in value]
    # Four digits would be too few. 43.4995% would become 43.5%, and a table would print 44%.
    return round(value, 6) if isinstance(value, float) else value


def saved(week: str) -> dict:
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


def table(rows: Sequence[Sequence[str]], widths: Sequence[int]) -> str:
    """Line up a small table for the terminal. The first column is text, the rest are numbers."""
    lines = []
    for first, *cells in rows:
        numbers = "".join(f"{c:>{w}}" for c, w in zip(cells, widths[1:], strict=True))
        lines.append(f"{first:<{widths[0]}}{numbers}".rstrip())
    return "\n".join(lines)


def command(
    week: str,
    experiment: Callable[[], dict],
    summary: Callable[[dict], str],
    draw: Callable[[dict], Figure],
    more_figures: dict[str, Callable[[dict], Figure]] | None = None,
    **parts: Callable[..., str],
) -> None:
    """Print one experiment. With --save, also update its result file and its figures.

    Each extra part gets an option of its own, such as --honest or --price 5, and is printed
    instead. The option takes a number if the part does.
    """
    parser = argparse.ArgumentParser(description=experiment.__doc__)
    parser.add_argument("--save", action="store_true", help="update the saved result and figure")
    for name, part in parts.items():
        kind = {"type": float} if signature(part).parameters else {"action": "store_true"}
        parser.add_argument(f"--{name.replace('_', '-')}", help=part.__doc__, **kind)
    options = parser.parse_args()
    for name, part in parts.items():
        if (chosen := getattr(options, name)) not in (None, False):
            print(part() if chosen is True else part(chosen))
            return
    result = readable(experiment())
    print(summary(result))
    if options.save:
        text = json.dumps(result, indent=1) + "\n"
        (HERE / "results" / f"{week}.json").write_text(text, encoding="utf-8")
        plt.switch_backend("Agg")
        others = {f"{week}-{name}": make for name, make in (more_figures or {}).items()}
        for name, make in {week: draw, **others}.items():
            make(saved(week)).savefig(HERE / "figures" / f"{name}.png", dpi=150, facecolor="white")
