"""W05 in three models: how many copies, copies or length, and how much order has to stay?

This run takes minutes, so it isn't in the notebook. It gives the same random words to GPT-2,
SmolLM2 and Qwen2.5, and tries the scores of W05b in each of them. The paragraphs come from the same
course pages, but they aren't the same ones: each model cuts words into tokens in its own way, and
we take 40 from the paragraphs that are long enough.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w05, w05b
from . import gpt2_core as core

MODELS = tuple(decoders.MODELS)
UNIT, COPIES = w05.UNIT, w05.COPIES
UNITS = 12, 6, 3  # tokens that we repeat, always up to 24 tokens
SHORT = 24
FEWER = 3, 6  # words per copy, always three copies
CHUNKS = 1, 2, 3, 12  # words that stay together when we shuffle a list
KEPT = 3  # chunks of this size, for the price of single words


def in_chunks(row: list[int], size: int, chance: random.Random) -> list[int]:
    """The list, and then five more copies with its chunks in a new order."""
    chunks = [row[at : at + size] for at in range(0, len(row), size)]
    text = list(row)
    for _ in range(COPIES - 1):
        for chunk in chance.sample(chunks, len(chunks)):
            text += chunk
    return text


def first_exercise(model: decoders.Decoder, lists: list[list[int]], paragraphs: Tensor) -> dict:
    """`paragraphs` are the log-probabilities of their tokens, `[text, token]`."""
    count, chance = len(lists), random.Random(1)

    def given(rows: list[list[int]]) -> Tensor:
        return w05b.log_probs(model, torch.tensor(rows))

    def wins(texts: Tensor) -> dict:
        """Against the paragraphs, cut to the same length."""
        return w05.share_won(texts.mean(1), paragraphs[:, : texts.shape[1]].mean(1))

    chunks = {size: given([in_chunks(row, size, chance) for row in lists]) for size in CHUNKS}
    loop = chunks[UNIT]
    last = chunks[KEPT][:, -UNIT:].mean(0).view(-1, KEPT)  # the newest copy, by chunk
    return {
        "texts": count,
        "wins": [wins(loop[:, : UNIT * copies]) for copies in range(1, COPIES + 1)],
        "newest copy": loop.view(count, COPIES, UNIT).mean((0, 2)).tolist(),
        "paragraphs": [
            paragraphs[:, : UNIT * copies].mean().item() for copies in range(1, COPIES + 1)
        ],
        "copies or length": {
            str(unit): wins(given([row[:unit] * (SHORT // unit) for row in lists]))
            for unit in UNITS
        },
        "three copies": {
            str(unit): wins(given([row[:unit] * 3 for row in lists])) for unit in FEWER
        },
        "chunks": {str(size): wins(one) for size, one in chunks.items()},
        "first word of a chunk": last[:, 0].mean().item(),
        "other words of a chunk": last[:, 1:].mean().item(),
    }


@torch.no_grad()
def experiment(models: Sequence[str] = MODELS, count: int = w05b.COUNT) -> dict:
    """The first exercise's questions and the second exercise's scores, in all three models."""
    scores = {w05b.PLAIN: w05b.usual, w05b.WINDOW: w05b.worst_window}
    scores[w05b.NEW] = w05b.new_words_score
    found = {}
    for name in models:
        model = decoders.load(name)
        texts = w05b.make_texts(model, count)
        given = w05b.read(model, texts)
        lists = texts[w05b.LOOP][:, :UNIT].tolist()
        found[name] = {
            "first": first_exercise(model, lists, given[w05.REAL]),
            "second": w05b.compare(scores, texts, given),
        }
    return found


def row_of(name: str, values: Sequence[str]) -> str:
    return f"  {name:<44}" + "".join(f"{value:>19}" for value in values)


def summary(result: dict) -> str:
    """Every number that the guide quotes."""
    lines = []
    for name, row in result.items():
        first = row["first"]
        lines += [
            f"{name} ({first['texts']} texts of each kind)",
            row_of("copies", [str(one) for one in range(1, COPIES + 1)]),
            row_of("random words win", [w05.shares(one, "share") for one in first["wins"]]),
            row_of("score of the newest copy", [f"{one:.2f}" for one in first["newest copy"]]),
            row_of("score of the paragraphs", [f"{one:.2f}" for one in first["paragraphs"]]),
            f"  {SHORT} tokens in all: "
            + ", ".join(
                f"{SHORT // int(unit)} x {unit} wins {w05.shares(one, 'share')}"
                for unit, one in first["copies or length"].items()
            ),
            "  three copies of fewer words: "
            + ", ".join(
                f"{unit} words win {w05.shares(one, 'share')}"
                for unit, one in first["three copies"].items()
            ),
            f"  {COPIES} copies, words that stay together: "
            + ", ".join(
                f"{size}: {w05.shares(one, 'share')}" for size, one in first["chunks"].items()
            ),
            (
                f"  chunks of {KEPT}, newest copy: first word {first['first word of a chunk']:.1f}, "
                f"other words {first['other words of a chunk']:.1f}"
            ),
            *(f"  {line}" for line in w05b.comparison(row["second"])),
            "",
        ]
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """How often repeated random words beat a paragraph, in each model."""
    looks = {"GPT-2": core.ORANGE, "SmolLM2": core.BLUE, "Qwen2.5": core.AQUA}
    copies = range(1, COPIES + 1)
    figure, axis = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    for place, (name, row) in enumerate(result.items()):
        rows = row["first"]["wins"]
        across = [one + 0.06 * (place - 1) for one in copies]
        heights = [100 * one["share"] for one in rows]
        low, high = ([100 * one["interval"][end] for one in rows] for end in (0, 1))
        axis.vlines(across, low, high, color=looks[name], linewidth=1.4, alpha=0.6)
        axis.plot(across, heights, "o-", color=looks[name], linewidth=2, markersize=5)
        axis.text(4.3, 40 - 12 * place, name, color=looks[name], fontweight="bold")
    axis.set_ylim(-4, 104)
    axis.set_xticks(copies)
    axis.set_yticks(range(0, 101, 25), [f"{tick}%" for tick in range(0, 101, 25)])
    axis.set_xlabel(f"Copies of the same {UNIT} random words", color=core.MUTED)
    axis.set_ylabel("Score above a real paragraph", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "Repeated random words against paragraphs, in three models")


if __name__ == "__main__":
    core.command("W05_models", experiment, summary, draw)
