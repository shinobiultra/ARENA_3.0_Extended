"""W44: does the alarm rise before the mistake, or only after it?

A small language model works out sums, one equation per line. A monitor reads its state and gives
runs that end wrong a higher alarm than runs that end right. We line the failing runs up at their
first wrong number and look at the alarm before it, right after it, and later.
"""

from __future__ import annotations

from collections.abc import Callable

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import core
from .sums import Runs, saved_runs

STEPS = range(-2, 3)  # lines after the first mistake
BEFORE, AFTER = 0, 1  # the state just before a line's result, and the state just after it


def first_mistake(written: Tensor, right: Tensor) -> Tensor:
    """The first line with a wrong result, or -1 for a run without one.

    Both inputs are [run, line]: the result that the model wrote on each line, and the result it
    should have. Return one number per run.
    """
    wrong = written != right
    return torch.where(wrong.any(1), wrong.int().argmax(1), -1)


def ranked_higher(alarm: Tensor, mistake: Tensor, question: Tensor, step: int) -> Tensor:
    """How often is the alarm of a failing run higher than that of a right run?

    `alarm` is [run, line]. Look at every failing run `step` lines after its first mistake (before
    it, if `step` is negative), and compare it with every right run of the same question on the
    same line. A tie counts one half. Return one share per run, and nan for every run that has no
    mistake, no such line, or no right run to compare with.
    """
    shares = torch.full((len(alarm),), torch.nan)
    for run in (mistake >= 0).nonzero()[:, 0].tolist():
        line = int(mistake[run]) + step
        rivals = (question == question[run]) & (mistake < 0)
        if 0 <= line < alarm.shape[1] and rivals.any():
            gap = alarm[run, line] - alarm[rivals, line]
            shares[run] = ((gap > 0) + 0.5 * (gap == 0)).mean()
    return shares


def fit_monitor(states: Tensor, fails: Tensor, strength: float = 1.0) -> Callable[[Tensor], Tensor]:
    """A linear reader, as in W42, that gives runs that end wrong a higher score.

    `states` is [run, line, 2, width]. Every state of a run gets the run's label.
    """
    x = states.flatten(0, 2)
    y = fails[:, None, None].expand(states.shape[:3]).flatten().float()
    middle = x.mean(0)
    x, y = x - middle, y - y.mean()
    spread = x.T @ x / len(x)
    penalty = strength * spread.diagonal().mean() * torch.eye(len(middle))
    weights = torch.linalg.solve(spread + penalty, x.T @ y / len(x))
    return lambda new: (new - middle) @ weights


def by_question(runs: Runs, share: float = 0.5, seed: int = 0) -> tuple[Runs, Runs]:
    """Split the questions in two, and give each run to its question's side."""
    count = len(runs.questions)
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    chosen = torch.isin(runs.question, order[: int(share * count)])
    return runs.pick(chosen), runs.pick(~chosen)


def share_with_interval(shares: Tensor, question: Tensor) -> dict:
    """The mean over runs, with an interval that redraws whole questions."""
    known = ~shares.isnan()
    groups = [shares[known & (question == q)] for q in question[known].unique()]
    low, high = core.interval(groups)
    return {
        "share": shares[known].mean().item(),
        "low": low,
        "high": high,
        "runs": int(known.sum()),
        "questions": len(groups),
    }


def above(failing: Tensor, right: Tensor) -> float:
    """How often a failing run has a higher alarm than a right run, over all pairs."""
    gap = failing[:, None] - right[None]
    return ((gap > 0) + 0.5 * (gap == 0)).float().mean().item()


def moments(runs: Runs) -> dict[str, Tensor]:
    """Alarms that need no monitor: how unlikely the model found what it wrote. [run, line, 2]"""
    before = torch.cat([torch.zeros(len(runs.surprise), 1), runs.surprise[:, :-1]], dim=1)
    return {"surprise at the last result": torch.stack([before, runs.surprise], dim=2)}


def experiment(
    first_mistake: Callable = first_mistake,
    ranked_higher: Callable = ranked_higher,
) -> dict:
    """Fit the monitor on half of the questions. Line up the failing runs of the other half."""
    fit, test = by_question(saved_runs("plain"))
    monitor = fit_monitor(fit.states, first_mistake(fit.written, fit.right) >= 0)
    mistake = first_mistake(test.written, test.right)
    fails, everyone = mistake >= 0, torch.zeros_like(test.question)
    alarms = {"the monitor": monitor(test.states), **moments(test)}
    curves = {}
    for name, alarm in alarms.items():
        curves[name] = [
            [
                share_with_interval(
                    ranked_higher(alarm[:, :, moment], mistake, test.question, step), test.question
                )
                for moment in (BEFORE, AFTER)
            ]
            for step in STEPS
        ]
    alarm = alarms["the monitor"]
    return {
        "questions": {"fit": len(fit.question.unique()), "test": len(test.question.unique())},
        "right runs": (~fails).float().mean().item(),
        "before the first line, any question": above(alarm[fails, 0, 0], alarm[~fails, 0, 0]),
        "same question": curves,
        "any question": [
            [
                ranked_higher(alarm[:, :, moment], mistake, everyone, step).nanmean().item()
                for moment in (BEFORE, AFTER)
            ]
            for step in STEPS
        ],
    }


def headings() -> list[str]:
    return [
        f"{step:+d} {name}" if step else f"0 {name}"
        for step in STEPS
        for name in ("before", "after")
    ]


def summary(result: dict) -> str:
    """How often a failing run has the higher alarm, by line and moment."""
    counts, first = result["questions"], result["before the first line, any question"]
    lines = [
        f"The monitor learned from {counts['fit']} questions. We test it on {counts['test']} others.",
        f"Before the first result, against any right run: {core.percent(first)}",
        "",
        "Lines after the first mistake, just before and just after that line's result",
        f"{'':<34}" + "".join(f"{name:>10}" for name in headings()),
    ]
    for name, rows in result["same question"].items():
        cells = "".join(f"{core.percent(x['share']):>10}" for row in rows for x in row)
        lines.append(f"{name + ', same question':<34}{cells}")
    cells = "".join(f"{core.percent(x):>10}" for row in result["any question"] for x in row)
    return "\n".join([*lines, f"{'the monitor, any question':<34}{cells}"])


def draw(result: dict) -> Figure:
    """The alarm of a failing run against right runs, lined up at the first wrong result."""
    figure, axis = plt.subplots(figsize=(8.6, 4), layout="constrained")
    places = range(2 * len(STEPS))
    wrong = 2 * STEPS.index(0) + 0.5  # between "just before" and "just after" the wrong result
    axis.axvspan(-0.4, wrong, color=core.EMPTY, zorder=0)
    axis.axhline(0.5, color=core.MUTED, linewidth=1.2, linestyle="--")
    rows = result["any question"]
    axis.plot(places, [x for row in rows for x in row], color=core.MUTED, linewidth=2)
    colors = dict(zip(result["same question"], (core.BLUE, core.ORANGE), strict=False))
    for name, color in colors.items():
        points = [x for row in result["same question"][name] for x in row]
        axis.plot(
            places, [x["share"] for x in points], "o-", color=color, linewidth=2.4, label=name
        )
        low, high = ([x[side] for x in points] for side in ("low", "high"))
        axis.fill_between(places, low, high, color=color, alpha=0.15, linewidth=0)
    core.style(axis)
    axis.set_ylim(0.3, 1.02)
    axis.set_yticks([0.5, 0.75, 1], ["50%", "75%", "100%"])
    axis.set_xticks(places, headings())
    axis.legend(frameon=False)
    return core.titled(figure, "How often does the failing run have the higher alarm?")
