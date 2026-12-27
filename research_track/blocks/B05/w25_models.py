"""W25's second exercise with a third C, in two models, two sentences and for new countries.

This run takes minutes, so it isn't in the notebook. C comes from the sentence that asks for the
capital, or from the one that asks for the language. It never sees a country that we test.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from matplotlib.figure import Figure

from . import gpt2_core as core
from . import w25b

# Model -> run -> sentence, seed. The second sentence is one that the model can answer. With seed 1,
# none of the twelve edited countries was edited with seed 0.
RUNS = {
    "GPT-2": {
        "as in the notebook": ("government", 0),
        "second sentence": ("city", 0),
        "new countries": ("government", 1),
    },
    "SmolLM2": {
        "as in the notebook": ("government", 0),
        "second sentence": ("called", 0),
        "new countries": ("government", 1),
    },
}
LANGUAGE = w25b.OTHERS["language"][0]


def one_run(name: str, sentence: str, seed: int, edits: int = w25b.EDITS) -> dict:
    setup = w25b.Setup(name, sentence, edits, seed)
    found = w25b.compare(
        setup,
        w25b.side_effects,
        {
            "plain": None,
            "C from the capital question": setup.moment_of(setup.template),
            "C from the language question": setup.moment_of(LANGUAGE),
        },
    )
    del found["example"]
    return {**found, "edited countries": [fact.country for fact in setup.edited]}


@torch.no_grad()
def experiment(models: Sequence[str] = tuple(RUNS)) -> dict:
    """Edit twelve capitals in three ways, three times per model."""
    return {
        name: {run: one_run(name, *settings) for run, settings in RUNS[name].items()}
        for name in models
    }


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, runs in result.items():
        for run, row in runs.items():
            methods = row["methods"]
            lines += [
                (
                    f"{name}, {run}: {row['sentence'].format('...')} ({row['known']} of "
                    f"{row['one-token pairs']} known, {row['edits']} edits)"
                ),
                *(
                    line
                    for way, title in w25b.TITLES.items()
                    for line in (f"Broken if {title}:", *w25b.damage(methods, way))
                ),
                w25b.after_no_failure(row["edits"]),
                "The new capital is the likeliest word of all: "
                + ", ".join(
                    f"{found['took hold']} of {row['edits']}" for found in methods.values()
                ),
                *w25b.own(methods),
                "",
            ]
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """The three edits with the prompts of the notebook."""
    return w25b.draw({name: runs["as in the notebook"] for name, runs in result.items()})


if __name__ == "__main__":
    core.command("W25_models", experiment, summary, draw)
