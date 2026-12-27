"""W17 in all twelve layers: the dictionary against PCA. And two dictionaries on 256 lists.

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
from . import gpt2_dictionary as dictionaries
from .w16_layers import Damage, every_state, finish, layer_dictionary
from .w16b import ratio

LAYERS = tuple(range(core.LAYERS))
PAIR = 12288, 24576  # two dictionaries that the yardsticks rank differently
LISTS = 256
BATCH = 32


def on_lists(states: Tensor, copy: Tensor, layer: int, tokens: Tensor) -> Tensor:
    """The share of right words in the second pass of each list."""
    logits = finish(w16.with_start(states, copy), layer)[:, 1:]
    return w17.right_words(logits, tokens).mean(1)


def one_layer(
    layer: int, pages: Tensor, repeated: Tensor, tokens: Tensor, fits: dict[str, Tensor]
) -> dict:
    """The dictionary of one layer, and PCA with the same error, fitted on each kind of text."""
    found, damage = layer_dictionary(layer), Damage(pages, layer)
    words, listed = pages[:, 1:], repeated[:, 1:]
    copy = found.decode(found.encode(words))
    from_copy = damage(copy)
    row: dict = {
        "GPT-2": {"right words": w17.average(on_lists(repeated, listed, layer, tokens))},
        "dictionary": {
            "numbers": (found.encode(words) > 0).float().sum(-1).mean().item(),
            "damage on the pages": w17.average(from_copy),
            "right words": w17.average(
                on_lists(repeated, found.decode(found.encode(listed)), layer, tokens)
            ),
        },
    }
    for name, elsewhere in fits.items():
        flat = words.flatten(0, 1), elsewhere, copy.flatten(0, 1)
        _, same, needed = w17b.rival(*flat, 1)
        other, *_ = w17b.rival(listed.flatten(0, 1), elsewhere, listed.flatten(0, 1), needed)
        from_same = damage(same.view_as(words))
        row[name] = {
            "numbers": needed,
            "damage on the pages": w17.average(from_same),
            "copy over PCA": ratio(from_copy, from_same),
            "right words": w17.average(on_lists(repeated, other.view_as(listed), layer, tokens)),
        }
    return row


def two_dictionaries(lists: int) -> dict:
    """The second pass of many lists with two dictionaries: right words against KL divergence."""
    tokens = w17.lists_twice(lists)
    second = slice(w17.ITEMS, -1)
    kept: dict[str, list[Tensor]] = {}
    for some in tokens.split(BATCH):
        states = dictionaries.states_before_dictionary(some)
        own = w17.predict(states, states[:, 1:])[:, second].log_softmax(-1)
        for width in PAIR:
            found = dictionaries.dictionary(width)
            new = w17.predict(states, found.decode(found.encode(states[:, 1:])))
            right = w17.right_words(new, some).mean(1)
            log = new[:, second].log_softmax(-1)
            divergence = (own.exp() * (own - log)).sum(-1).mean(1)
            kept.setdefault(str(width), []).append(torch.stack([right, divergence]))
    scores = {name: torch.cat(parts, 1) for name, parts in kept.items()}
    small, large = (scores[str(width)] for width in PAIR)
    return {
        "lists": lists,
        "widths": {
            name: {"right words": w17.average(right), "divergence": w17.average(divergence)}
            for name, (right, divergence) in scores.items()
        },
        "larger minus smaller": {
            "right words": w17.average(large[0] - small[0]),
            "divergence": w17.average(large[1] - small[1]),
        },
    }


@torch.no_grad()
def experiment(
    layers: tuple[int, ...] = LAYERS, texts: int = 12, lists: int = 32, many: int = LISTS
) -> dict:
    """The rival of the second exercise in every layer, then the two largest dictionaries."""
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
    result = {"texts": texts, "lists": lists, "layers": rows}
    if many:
        result["two dictionaries"] = two_dictionaries(many)
    return result


def summary(result: dict) -> str:
    """Damage and job in every layer, then the two dictionaries."""
    fits = w17b.PAGES, w17b.LISTS
    lines = [
        "PCA with the dictionary's error, in every layer. KL on the pages, right words on the lists",
        f"{'after':>5}{'dictionary':>21}" + "".join(f"{f'PCA from {name}':>41}" for name in fits),
        f"{'':>5}{'KL':>8}{'right':>13}"
        + f"{'numbers':>10}{'KL':>7}{'ratio':>13}{'right':>11}" * 2,
    ]
    for layer, row in result["layers"].items():
        own = row["dictionary"]
        line = (
            f"{layer:>5}{own['damage on the pages']['mean']:>8.3f}"
            f"{w17.percent(own['right words']['mean']):>13}"
        )
        for name in fits:
            one = row[name]
            low, high = one["copy over PCA"]["interval"]
            line += (
                f"{one['numbers']:>10}{one['damage on the pages']['mean']:>7.3f}"
                f"{f'{low:.2f} to {high:.2f}':>13}{w17.percent(one['right words']['mean']):>11}"
            )
        lines.append(line)
    lines.append("(ratio: the dictionary's damage over PCA's, 95% interval over texts)")
    if "two dictionaries" in result:
        found = result["two dictionaries"]
        lines += ["", f"second pass of {found['lists']} lists", f"{'':<20}{'right':>22}{'KL':>24}"]
        lines += [
            f"{f'{int(name):,} features':<20}{precise(row['right words']):>22}"
            f"{w16.spread(row['divergence']):>24}"
            for name, row in found["widths"].items()
        ]
        gap = found["larger minus smaller"]
        lines.append(
            f"{'difference':<20}{precise(gap['right words']):>22}{w16.spread(gap['divergence']):>24}"
        )
    return "\n".join(lines)


def precise(row: dict) -> str:
    """A share in percent, with one digit after the point."""
    low, high = row["interval"]
    return f"{100 * row['mean']:.1f} [{100 * low:.1f}, {100 * high:.1f}]"


def draw(result: dict) -> Figure:
    """The job on the lists in every layer, for the dictionary and both PCAs."""
    layers = result["layers"]
    across = [int(layer) for layer in layers]
    looks = {
        "GPT-2": (core.MUTED, "own states"),
        "dictionary": (core.ORANGE, "dictionary"),
        w17b.LISTS: (core.AQUA, "PCA, fitted on our\npages and other lists"),
        w17b.PAGES: (core.BLUE, "PCA, fitted on\nour pages"),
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
    places = w17b.apart(ends, 0.1)
    for (color, label), place in zip(looks.values(), places, strict=True):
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
