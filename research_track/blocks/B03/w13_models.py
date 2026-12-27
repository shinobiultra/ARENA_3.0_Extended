"""W13 in three models: coin flips, synonyms and German articles, asked in the same way.

This run takes minutes, so it isn't in the notebook. Every model gets the nouns that it stores as
one token in both forms, and is read after half of its blocks.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w13, w13b
from . import gpt2_core as core
from .nouns import LIVING, SYNONYMS, THINGS

MODELS = tuple(decoders.MODELS)


def coin_exams(rows: w13b.Rows) -> dict:
    """The three exams of W13, on coin flips and on living or not."""
    living = [1.0 if pair in LIVING else -1.0 for pair in rows.pairs]
    states = rows.states.view(*rows.shape, -1)
    tokens = rows.tokens.view(rows.shape)[:, :, 0]
    result = w13.exams(
        w13.outside_scores, states, tokens, torch.tensor(living, dtype=torch.float64)
    )
    return {split: {key: row[key] for key in ("coin", "living")} for split, row in result.items()}


def over_tokens(
    labels: Tensor, tokens: Tensor, nouns: Tensor, guess: w13b.Guess, generator: torch.Generator
) -> Tensor:
    """The wrong control, `w13b.BROKEN`: after this shuffle, *dog* and *dogs* can have two labels."""
    names, member = tokens.unique(return_inverse=True)
    of_token = torch.empty(len(names), dtype=labels.dtype)
    of_token[member] = labels
    shuffled = of_token[torch.randperm(len(names), generator=generator)][member]
    right = [guess(one, groups) == one for one in (labels, shuffled) for groups in (tokens, nouns)]
    return torch.stack(right).unflatten(0, (2, 2))


def wrong_shuffle(name: str) -> dict:
    rows = w13b.Rows(decoders.load(name), THINGS)
    probers = [w13b.Prober(rows.states, seed) for seed in range(w13b.ROUNDS)]
    return w13b.exam(rows, w13b.articles_of(rows), over_tokens, probers)["shuffled"]


def one_model(name: str) -> dict:
    model = decoders.load(name)
    nouns, similar = w13b.Rows(model, LIVING + THINGS), w13b.Rows(model, SYNONYMS)
    states = similar.states.view(*similar.shape, -1)
    tokens = similar.tokens.view(similar.shape)[:, :, 0]
    pairs = w13.exams(w13.outside_scores, states, tokens, splits=("token",))
    return {
        "nouns": len(nouns.pairs),
        "exams": coin_exams(nouns),
        "synonym pairs": len(similar.pairs),
        "synonyms": pairs["token"]["coin"],
    }


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS) -> dict:
    """Give three models the exams of W13 and the German articles of W13b."""
    result: dict = {"coins": {}, "articles": {}, "shuffled over tokens": {}}
    for name in models:
        result["coins"][name] = one_model(name)
        result["articles"][name] = w13b.one_model(name, w13b.against_shuffled, w13b.ROUNDS)
        result["shuffled over tokens"][name] = wrong_shuffle(name)
    return result


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = [
        f"{'coin flips':<12}{'nouns':>6}  "
        + "".join(f"{split:<18}" for split in w13.SPLITS.values())
        + f"{'living, new noun':<18}{'synonyms, new token':<20}"
    ]
    for name, row in result["coins"].items():
        exams = row["exams"]
        lines.append(
            f"{name:<12}{row['nouns']:>6}  "
            + "".join(f"{w13b.show(exams[split]['coin']):<18}" for split in w13.SPLITS)
            + f"{w13b.show(exams['noun']['living']):<18}{w13b.show(row['synonyms']):<20}"
        )
    lines += ["", "der, die or das, shuffled over tokens instead of nouns"]
    lines += [
        f"  {name:<10}" + ", ".join(f"{split} {w13b.show(row[split])}" for split in w13b.SPLITS)
        for name, row in result["shuffled over tokens"].items()
    ]
    return "\n".join(
        [*lines, "", w13b.summary(result["articles"]), w13b.second_summary(result["articles"])]
    )


def draw(result: dict) -> Figure:
    """Right guesses about coin flips in each model, for each thing we hold out."""
    figure, axis = plt.subplots(figsize=(8.4, 3.6), layout="constrained")
    colors = core.BLUE, core.ORANGE, core.AQUA
    for y, (split, title) in enumerate(w13.SPLITS.items()):
        for index, (name, row) in enumerate(result["coins"].items()):
            one, up = row["exams"][split]["coin"], 0.27 * (index - 1)
            low, high = (100 * edge for edge in one["interval"])
            axis.barh(y + up, 100 * one["rate"], height=0.25, color=colors[index % 3])
            axis.plot([low, high], [y + up] * 2, color=core.INK, linewidth=1.3)
            text = f"{100 * one['rate']:.0f}%" + ("" if y else f"  {name}")
            axis.text(high + 1.5, y + up, text, va="center", color=core.INK)
        axis.text(-1.5, y, title.capitalize(), ha="right", va="center", color=core.INK)
    axis.plot([50, 50], [-0.45, 2.45], color=core.INK, linewidth=1, linestyle=(0, (4, 3)))
    axis.set_yticks([])
    axis.set_ylim(2.5, -0.5)
    axis.set_xlim(0, 120)
    axis.set_xticks(range(0, 101, 25))
    axis.set_xlabel("Right guesses about coin flips (%). Dashed: guessing", color=core.MUTED)
    core.style(axis)
    return core.titled(figure, "What a probe gets right when the labels are coin flips")


if __name__ == "__main__":
    core.command("W13_models", experiment, summary, draw)
