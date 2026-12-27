"""W04 in three models: where does the sham fail, what does a donor need, and does the step work?

This run takes minutes, so it isn't in the notebook. It repeats the copies of W04 and W04b in
GPT-2, SmolLM2 and Qwen2.5, at the same share of the depth.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w04, w04b
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)
LANGUAGE = w04.LANGUAGE
SENTENCES = (LANGUAGE, *w04.SENTENCES, *w04.DONORS)  # every donor sentence of W04


def curves(study: w04b.Study) -> dict:
    """Copy the country after 0, 1, 2 ... blocks: from the twin, and from the wine sentence."""
    model, place = study.model, study.place
    frame = w04b.FRAME.format(example="Germany", capital=study.example)
    prompt, wine = (
        model.states(model.encode([one.format(country) for country in study.countries]))
        for one in (frame, w04b.WINE)
    )
    example = model.token(f" {study.example}")
    found = {"twin": [], "sham": [], "sham says the example": []}

    def best(blocks: int, donors: Tensor) -> Tensor:
        edited = prompt[:, blocks].clone()
        edited[:, place] = donors
        return model.lens(model.run_from(blocks, edited)[:, -1]).argmax(-1)

    for blocks in range(model.layers + 1):
        twin = best(blocks, prompt[:, blocks, place].roll(-1, 0))
        sham = best(blocks, wine[:, blocks, place])
        found["twin"].append(int((twin == study.capitals.roll(-1)).sum()))
        found["sham"].append(int((sham == study.capitals).sum()))
        found["sham says the example"].append(int((sham == example).sum()))
    return found


def window(rows: dict, countries: int) -> list[int]:
    """The blocks where the twin moves most answers and the sham loses most of them."""
    return [
        blocks
        for blocks, (twin, sham) in enumerate(zip(rows["twin"], rows["sham"], strict=True))
        if twin > countries / 2 > sham
    ]


def first_exercise(name: str, count: int | None = None) -> dict:
    study = w04b.Study(name, count=count)
    rows = curves(study)
    countries = len(study.countries)
    return {
        "blocks": study.blocks,
        "of": study.model.layers,
        "tried": len(w04.table()[:count]),
        "countries": countries,
        "curves": rows,
        "window": window(rows, countries),
        "twin": study.outcome(study.states[:, study.place]),
        "donors": {one: study.outcome(study.donors(one), further=0) for one in SENTENCES},
    }


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS, count: int | None = None) -> dict:
    """Both exercises of W04, in all three models."""
    return {
        name: {"first": first_exercise(name, count), "second": w04b.one_model(name, count=count)}
        for name in models
    }


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        first = row["first"]
        lines += [
            f"{name}: {first['countries']} of {first['tried']} countries",
            (
                f"  the sham loses most capitals, and the twin still works, after "
                f"{first['window']} of {first['of']} blocks"
            ),
            f"  after ... blocks       {''.join(f'{at:>4}' for at in range(first['of'] + 1))}",
            *(
                f"  {kind:<23}{''.join(f'{one:>4}' for one in counts)}"
                for kind, counts in first["curves"].items()
            ),
            f"  after {first['blocks']} blocks{'':<49}{'old capital':>16}{'Berlin':>9}",
            f"  {'twin: names the next capital':<63}{w04b.of(first['twin']):>10}",
            *(
                f"  {sentence.format('...'):<63}{w04b.of(one):>10} "
                f"{w04b.bounds(one):<12}{one['example']:>3}"
                for sentence, one in first["donors"].items()
            ),
            "",
            *(f"  {line}" for line in w04b.summary(row["second"]).splitlines()),
            "",
        ]
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """The twin and the sham through the depth of each model."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(10, 3.8), sharey=True, layout="constrained", squeeze=False
    )
    looks = {
        "twin": (core.BLUE, "-", "another country, same prompt:\nnames its capital"),
        "sham": (core.ORANGE, "-", "same country, wine sentence:\nkeeps the old capital"),
        "sham says the example": (core.ORANGE, ":", "the same copy:\nsays Berlin"),
    }
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        first = row["first"]
        for color, dash, _, counts in (
            (*looks[kind], counts) for kind, counts in first["curves"].items()
        ):
            heights = [100 * one / first["countries"] for one in counts]
            axis.plot(range(len(heights)), heights, dash, color=color, linewidth=2.2)
        axis.axvline(first["blocks"], color=core.GRID, linewidth=6, zorder=0)
        axis.set_title(f"{name}, {first['of']} blocks", loc="left", fontsize=11)
        axis.set_ylim(-4, 104)
        axis.set_yticks(range(0, 101, 25), [f"{tick}%" for tick in range(0, 101, 25)])
        core.style(axis, grid="y")
    for color, dash, label in looks.values():
        axes[0][0].plot([], [], dash, color=color, linewidth=2.2, label=label)
    figure.legend(
        *axes[0][0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False,
        fontsize=9.5,
    )
    for axis in axes[0]:
        axis.set_xlabel("Blocks run before the copy", color=core.MUTED)
    axes[0][0].set_ylabel("Share of countries", color=core.MUTED)
    return core.titled(figure, "Copy one word's state, in three models")


if __name__ == "__main__":
    core.command("W04_models", experiment, summary, draw)
