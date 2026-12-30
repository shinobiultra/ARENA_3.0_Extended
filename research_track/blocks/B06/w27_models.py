"""W27 in three models: which readers find the capital, and does the lens need the state?

This run takes many minutes, so it isn't in the notebook. It repeats the readers of W27 in GPT-2,
SmolLM2 and Qwen2.5, gives the lens only the country's name, and averages over random tokens.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, push, w27, w27b
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)
AT_COUNTRY, LATER = w27.PLACES
ONE_BLOCK = "the name after one block, with the lens"
RANDOM = "one word later, averaged over random tokens"
ONLY_CAPITALS = "only the capitals compete"
LOGIT = "the name's vector, with the logit lens"
MINUS_STATE = "the name's vector without a lens minus the state with the lens, both by cosine"
RANDOM_DRAWS = 2


def random_tokens(model: decoders.Decoder, seed: int) -> Tensor:
    """As many tokens as in our averaging texts, drawn at random, after a start token."""
    tokens = w27b.tokens_of(model, push.TEXTS)
    generator = torch.Generator().manual_seed(seed)
    tokens[:, 1:] = torch.randint(1000, 20000, tokens[:, 1:].shape, generator=generator)
    return tokens


def one_model(name: str) -> dict:
    """Every reader in one model, at the same share of the depth."""
    model = decoders.load(name)
    layer = model.at_depth(w27b.READ_AFTER)
    countries, lens = w27b.Countries(model), w27b.Lens(model, layer)
    capitals, words = countries.capitals, w27b.word_vectors(model)
    states = {place: countries.states(sentence) for place, sentence in w27.PLACES.items()}

    def score(scores: Tensor) -> dict:
        return {
            **w27b.found(push.places(scores, capitals)),
            ONLY_CAPITALS: countries.first_choice(scores)["percent"],
        }

    def readers(place: str) -> dict:
        state = w27b.centered(states[place][layer])
        scores = lens(state)
        return {
            "logit lens": score(model.lens(state)),
            "J-lens": score(scores),
            "J-lens, the country's own name": w27b.found(push.places(scores, countries.names)),
        }

    places = {place: readers(place) for place in w27.PLACES}
    dots, unembed = lens(w27b.centered(states[AT_COUNTRY][layer])), model._parts[3].weight
    by_cosine = w27b.by_cosine(dots, unembed)
    places[AT_COUNTRY] |= {
        w27b.STATE_BY_COSINE: score(by_cosine),
        w27b.STATE_WORDS_TOO: score(w27b.by_cosine(dots, unembed, words_too=True)),
    }
    names = w27b.centered(words[countries.names])
    alike = w27b.cosines(words, countries.names)
    result = {
        "countries": len(countries.pairs),
        "of": len(push.CAPITALS),
        "blocks run": layer,
        "of blocks": model.layers,
        "places": places,
        "only the name": {
            w27b.NO_LENS: score(alike),
            w27b.WORDS_TOO: score(w27b.cosines(w27b.centered(words), countries.names)),
            LOGIT: score(model.lens(names)),
            w27b.WITH_LENS: score(lens(names)),
            ONE_BLOCK: score(lens(w27b.centered(states[AT_COUNTRY][1]))),
        },
        MINUS_STATE: w27.gap(push.places(alike, capitals), push.places(by_cosine, capitals)),
    }
    if name == MODELS[0]:
        later = w27b.centered(states[LATER][layer])
        result[RANDOM] = [
            score(w27b.Lens(model, layer, random_tokens(model, seed))(later))
            for seed in range(RANDOM_DRAWS)
        ]
    return result


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS) -> dict:
    """Repeat W27 and W27b in all three models."""
    return {name: one_model(name) for name in models}


# What we print and draw


def cell(row: dict) -> str:
    return f"{w27.percent(row)} {w27.spread(row)}"


def summary(result: dict) -> str:
    """Every number that the guide quotes."""

    def table(label: str, pairs: list[tuple[str, str]]) -> str:
        """One row: two columns for each model."""
        cells = "".join(f"{first:>15}{second:>7}" for first, second in pairs)
        return f"  {label:<60}{cells}".rstrip()

    def line(label: str, rows: list[dict]) -> str:
        return table(
            label,
            [
                (cell(row), f"{row[ONLY_CAPITALS]:.0f}%" if ONLY_CAPITALS in row else "")
                for row in rows
            ],
        )

    rows = list(result.values())
    lines = [
        "capital among the ten best words, and how often it comes first among the capitals",
        table("", [(name, "first") for name in result]),
        table("countries (of)", [(f"{row['countries']} ({row['of']})", "") for row in rows]),
        table(
            "blocks run (of)", [(f"{row['blocks run']} ({row['of blocks']})", "") for row in rows]
        ),
    ]
    for place in w27.PLACES:
        lines += ["", place]
        lines += [
            line(reader, [row["places"][place][reader] for row in rows])
            for reader in rows[0]["places"][place]
        ]
    lines += ["", "only the country's name"]
    lines += [
        line(label, [row["only the name"][label] for row in rows])
        for label in rows[0]["only the name"]
    ]
    lines += ["", MINUS_STATE]
    lines += [f"  {name}: {w27.points(row[MINUS_STATE])}" for name, row in result.items()]
    for name, row in result.items():
        cells = ", ".join(cell(draw) for draw in row.get(RANDOM, []))
        if cells:
            lines += ["", f"{name}, {RANDOM}: {cells}"]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """In each model, the name's vector and the J-lens on two states, all scored like a lens."""
    figure, axis = plt.subplots(figsize=(8.4, 3.6), layout="constrained")
    kinds = {
        "only the name's vector, logit lens": (
            core.ORANGE,
            lambda row: row["only the name"][LOGIT],
        ),
        "J-lens, state at the country": (
            core.BLUE,
            lambda row: row["places"][AT_COUNTRY]["J-lens"],
        ),
        "J-lens, state one word later": (core.AQUA, lambda row: row["places"][LATER]["J-lens"]),
    }
    for y, row in enumerate(result.values()):
        for offset, (label, (color, pick)) in zip((-0.27, 0, 0.27), kinds.items(), strict=True):
            one = pick(row)
            low, high = one["interval"]
            axis.barh(y + offset, one["percent"], height=0.24, color=color)
            axis.plot([low, high], [y + offset] * 2, color=core.INK, linewidth=1.2)
            text = w27.percent(one) + ("" if y else f"  {label}")
            axis.text(high + 2, y + offset, text, va="center", color=core.INK)
    axis.set_yticks(range(len(result)), list(result))
    axis.set_ylim(len(result) - 0.5, -0.5)
    axis.set_xlim(0, 155)
    axis.set_xticks(range(0, 101, 25))
    axis.set_xlabel("Capital among the ten best words (%)", color=core.MUTED, x=0.33)
    core.style(axis)
    axis.tick_params(axis="y", colors=core.INK)
    return core.titled(
        figure, "Capitals found in the name's vector, and by the J-lens in two states"
    )


if __name__ == "__main__":
    core.command("W27_models", experiment, summary, draw)
