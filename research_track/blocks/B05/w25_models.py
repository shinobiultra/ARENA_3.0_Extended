"""W25's second exercise with a third C, in two models, two sentences and for other countries.

This run takes minutes, so it isn't in the notebook. C comes from the sentence that asks for the
capital, or from the one that asks for the language. It never sees a country that we test. The last
two edits don't use C at all. They only take one direction out of the key: what the layer reads at a
country's name in that sentence, averaged over the countries that we don't test.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from matplotlib.figure import Figure

from . import gpt2_core as core
from . import w25b

RUNS = {  # model -> run -> sentence, seed. The second sentence is one that the model can answer.
    "GPT-2": {
        "as in the notebook": ("government", 0),
        "second sentence": ("city", 0),
        "other countries": ("government", 1),
    },
    "SmolLM2": {
        "as in the notebook": ("government", 0),
        "second sentence": ("called", 0),
        "other countries": ("government", 1),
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
            "capital question, only the average key": setup.average_key(setup.template),
            "language question, only the average key": setup.average_key(LANGUAGE),
        },
    )
    del found["example"]
    return found


@torch.no_grad()
def experiment(models: Sequence[str] = tuple(RUNS)) -> dict:
    """Edit twelve capitals in five ways, three times per model."""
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
                *w25b.written(methods),
                *w25b.own(methods),
                "",
            ]
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """The first three edits, with the prompts of the notebook."""
    shown = {name: dict(runs["as in the notebook"]) for name, runs in result.items()}
    for row in shown.values():
        row["methods"] = dict(list(row["methods"].items())[:3])
    return w25b.draw(shown)


if __name__ == "__main__":
    core.command("W25_models", experiment, summary, draw)
