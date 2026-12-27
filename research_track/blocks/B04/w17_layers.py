"""W17 in all twelve layers: the dictionary against PCA.

This run takes about 10 minutes, so it isn't in the notebook. Besides the files that the guide
lists, it needs the dictionaries of GPT-2's other layers, once (about 1.7 GB):

    hf download jbloom/GPT2-Small-SAEs-Reformatted --include "*/sae_weights.safetensors" \
        --revision 57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from torch import Tensor

from . import course_text, w16, w17, w17b
from . import gpt2_core as core
from .w16_layers import Damage, every_state, finish, layer_dictionary
from .w16b import apart

LAYERS = tuple(range(core.LAYERS))
PAID = "right words at the error on the lists"


def on_lists(states: Tensor, copy: Tensor, layer: int, tokens: Tensor) -> Tensor:
    """The share of right words in the second pass of each list."""
    logits = finish(w16.with_start(states, copy), layer)[:, 1:]
    return w17.right_words(logits, tokens).mean(1)


def one_layer(
    layer: int, pages: Tensor, repeated: Tensor, tokens: Tensor, fits: dict[str, Tensor]
) -> dict:
    """The dictionary of one layer, and PCA fitted on each kind of text. PCA keeps enough directions
    for the dictionary's error on the pages, then enough for its error on the lists."""
    found, damage = layer_dictionary(layer), Damage(pages, layer)
    words, listed = pages[:, 1:], repeated[:, 1:]
    copy, copied = (found.decode(found.encode(part)) for part in (words, listed))
    from_copy = damage(copy)
    row: dict = {
        "GPT-2": {"right words": w17.average(on_lists(repeated, listed, layer, tokens))},
        "dictionary": {
            "numbers": (found.encode(words) > 0).float().sum(-1).mean().item(),
            "damage on the pages": w17.average(from_copy),
            "explained on the lists": w17b.explained(listed.flatten(0, 1), copied.flatten(0, 1)),
            "right words": w17.average(on_lists(repeated, copied, layer, tokens)),
        },
    }
    for name, elsewhere in fits.items():
        flat = words.flatten(0, 1), elsewhere, copy.flatten(0, 1)
        _, same, needed = w17b.rival(*flat, 1)
        flat = listed.flatten(0, 1), elsewhere, copied.flatten(0, 1)
        other, paid, enough = w17b.rival(*flat, needed)
        from_same = damage(same.view_as(words))
        row[name] = {
            "numbers": needed,
            "damage on the pages": w17.average(from_same),
            "copy over PCA": w16.ratio(from_copy, from_same),
            "explained on the lists": w17b.explained(flat[0], other),
            "right words": w17.average(on_lists(repeated, other.view_as(listed), layer, tokens)),
            "numbers for the lists": enough,
            PAID: w17.average(on_lists(repeated, paid.view_as(listed), layer, tokens)),
        }
    return row


@torch.no_grad()
def experiment(layers: tuple[int, ...] = LAYERS, texts: int = 12, lists: int = 32) -> dict:
    """The rival of the second exercise in every layer."""
    tokens = w17.lists_twice(lists)
    pages = every_state(course_text.windows(texts + w17b.FIT_PAGES))
    repeated = every_state(tokens)
    others = every_state(w17.lists_twice(w17b.FIT_LISTS, w17b.OTHER_WORDS, seed=1))
    rows = {}
    for layer in layers:
        from_pages = pages[layer][texts:, 1:].flatten(0, 1)
        from_lists = others[layer][:, 1:].flatten(0, 1)
        fits = {w17b.PAGES: from_pages, w17b.LISTS: torch.cat([from_pages, from_lists])}
        rows[str(layer)] = one_layer(layer, pages[layer][:texts], repeated[layer], tokens, fits)
    return {"texts": texts, "lists": lists, "layers": rows}


def summary(result: dict) -> str:
    """Damage and job in every layer."""
    fits = w17b.PAGES, w17b.LISTS
    lines = [
        "PCA with the dictionary's error on the pages (first), then with its error on the lists",
        f"{'after':>5}{'dictionary':>26}" + "".join(f"{f'PCA from {name}':>65}" for name in fits),
        f"{'':>5}{'KL':>8}{'explained':>10}{'right':>8}"
        + f"{'numbers':>10}{'KL':>7}{'ratio':>14}{'explained':>10}{'right':>7}{'numbers':>10}{'right':>7}"
        * 2,
    ]
    for layer, row in result["layers"].items():
        own = row["dictionary"]
        line = (
            f"{layer:>5}{own['damage on the pages']['mean']:>8.3f}"
            f"{w17.percent(own['explained on the lists']):>10}"
            f"{w17.percent(own['right words']['mean']):>8}"
        )
        for name in fits:
            one = row[name]
            low, high = one["copy over PCA"]["interval"]
            line += (
                f"{one['numbers']:>10}{one['damage on the pages']['mean']:>7.3f}"
                f"{f'{low:.2f} to {high:.2f}':>14}"
                f"{w17.percent(one['explained on the lists']):>10}"
                f"{w17.percent(one['right words']['mean']):>7}{one['numbers for the lists']:>10}"
                f"{w17.percent(one[PAID]['mean']):>7}"
            )
        lines.append(line)
    lines.append(
        "(KL on the pages, right words on the lists. ratio: the dictionary's KL over PCA's, 95% "
        "interval over texts. explained: the share of variance on the lists)"
    )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The job on the lists in every layer, for the dictionary and both PCAs."""
    layers = result["layers"]
    across = [int(layer) for layer in layers]
    looks = {
        "GPT-2": (core.MUTED, "own states"),
        "dictionary": (core.ORANGE, "dictionary"),
        w17b.LISTS: (core.AQUA, "PCA, fitted on our\npages and other lists"),
        w17b.PAGES: (core.BLUE, "PCA, fitted on our pages"),
    }
    figure, axis = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    ends = []
    for name, (color, _) in looks.items():
        rows = [row[name]["right words"] for row in layers.values()]
        heights = [row["mean"] for row in rows]
        low, high = zip(*(row["interval"] for row in rows), strict=True)
        axis.fill_between(across, low, high, color=color, alpha=0.13, linewidth=0)
        axis.plot(across, heights, "o-", color=color, linewidth=2.3, markersize=5)
        ends.append(heights[-1])
    paid = [row[w17b.PAGES][PAID]["mean"] for row in layers.values()]
    axis.plot(across, paid, "o--", color=core.BLUE, linewidth=1.6, markersize=5, mfc="white")
    ends.append(paid[-1])
    places = apart(ends, 0.1)
    last = core.BLUE, "PCA, fitted on our pages,\nsame error on the lists"
    for (color, label), place in zip([*looks.values(), last], places, strict=True):
        axis.text(across[-1] + 0.3, place, label, color=color, va="center", fontweight="bold")
    axis.set_xlim(across[0] - 0.4, across[-1] + 3.4)
    axis.set_ylim(-0.03, 1.08)
    axis.set_xticks(across)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlabel("Blocks that ran before the copy", color=core.MUTED, x=0.4)
    axis.set_ylabel("Right words when GPT-2 repeats a list", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "Copies with the same error on our pages, at work on the lists")


if __name__ == "__main__":
    core.command("W17_layers", experiment, summary, draw)
