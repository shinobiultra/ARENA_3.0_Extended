"""W26 in three models: what can a sum do, and how much depends on the donor's prompt?

This run takes minutes, so it isn't in the notebook. It repeats W26's second exercise in GPT-2,
SmolLM2 and Qwen2.5, once with the prompt that repeats words and once with a much shorter one.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from . import decoders, w26, w26b
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)
OR = " x or"  # as in "rich or". We found it after we had seen the results with the other prompt.
PROMPTS = w26b.REPEAT, OR


def experiment(models: Sequence[str] = MODELS) -> dict:
    """Run W26's second exercise with two prompts for the donor, in all three models."""
    return {prompt: w26b.experiment(models=models, donor_prompt=prompt) for prompt in PROMPTS}


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    return "\n\n\n".join(w26b.summary(one) for one in result.values())


def draw(result: dict) -> Figure:
    """What the donor's prompt finds without any question, for both prompts."""
    models = {name: list(rows) for name, rows in result[OR]["models"].items()}
    figure, axes = plt.subplots(
        1, len(models), figsize=(9.6, 3.6), sharey=True, layout="constrained", squeeze=False
    )
    looks = {w26b.REPEAT: (core.MUTED, "cat -> cat. ... x ->"), OR: (core.ORANGE, "x or")}
    for axis, (name, questions) in zip(axes[0], models.items(), strict=True):
        for y, question in enumerate(questions):
            for offset, (prompt, (color, _)) in zip((-0.17, 0.17), looks.items(), strict=True):
                rate = 100 * result[prompt]["models"][name][question][w26b.ALONE]["rate"]
                axis.barh(y + offset, rate, height=0.3, color=color)
        axis.set_title(name, loc="left", fontsize=11, color=core.INK)
        axis.set_xlim(0, 104)
        axis.set_xticks(range(0, 101, 25))
        axis.set_xlabel("Right next word (%)", color=core.MUTED)
        core.style(axis)
        axis.tick_params(axis="y", colors=core.INK)
    questions = next(iter(models.values()))
    axes[0, 0].set_yticks(range(len(questions)), [w26.PLOTTED[one] for one in questions])
    axes[0, 0].set_ylim(len(questions) - 0.5, -0.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color, _ in looks.values()]
    figure.legend(
        handles,
        [f"the donor's prompt is \u201c{text}\u201d" for _, text in looks.values()],
        loc="outside lower center",
        ncols=2,
        frameon=False,
        labelcolor=core.INK,
    )
    return core.titled(figure, "What two prompts say about the donor when nobody asks a question")


if __name__ == "__main__":
    core.command("W26_models", experiment, summary, draw)
