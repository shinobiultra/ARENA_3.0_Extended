"""W18 between layers: does a dictionary of another layer have twins, too?

This run takes about 15 minutes, so it isn't in the notebook. Besides the files that the guide
lists, it needs the dictionaries of GPT-2's other layers, once (about 1.7 GB):

    hf download jbloom/GPT2-Small-SAEs-Reformatted --include "*/sae_weights.safetensors" \
        --revision 57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9

These twelve come from one recipe. The one for layer 8 is the "other run" of W18. We also rebuild
features (W18's second exercise) for two more pairs of dictionaries.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from torch import Tensor

from . import course_text, w18, w18b
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries
from .w16_layers import layer_dictionary

HOME = 8  # we look for the features of this layer everywhere
CUTOFFS = (w18.CUTOFF, 0.7)
OURS = "ours, layer 8"
BATCH = 32  # texts at a time


@torch.no_grad()
def counts_in_every_layer(runs: dict[int, dictionaries.Dictionary], texts: int) -> dict:
    """On how many words does each feature of each layer's dictionary fire?"""
    counts = {layer: torch.zeros(len(run.read)) for layer, run in runs.items()}
    for tokens in course_text.windows(texts).split(BATCH):
        resid = core.embed(tokens)
        for layer in range(core.LAYERS):
            if layer in runs:
                states = dictionaries.centered(resid)[:, 1:].flatten(0, 1)
                for part in states.split(2048):
                    counts[layer] += (runs[layer].encode(part) > 0).float().sum(0)
            resid, _ = core.run_block(layer, resid)
    return counts


def twins(found: w18.Match, counts: Tensor) -> dict:
    """The share of features and of firings with a twin, for both cutoffs."""
    rows = {}
    for cutoff in CUTOFFS:
        twin = found.mutual & (found.cosine > cutoff)
        rows[str(cutoff)] = {
            "share of features": twin.float().mean().item(),
            "share of firings": (counts[twin].sum() / counts.sum()).item(),
        }
    return rows


def on_the_same_words(ours: Tensor, neighbors: Tensor, distractors: Tensor, fit: w18b.Fit) -> list:
    """A tempting mistake: score on the words that chose the weights."""
    half = len(ours) // 2
    first = (torch.cat([part[:half]] * 2) for part in (ours, neighbors, distractors))
    return w18b.rebuild(*first, fit)


def other_pairs(picks: int) -> dict:
    """The second exercise for two more pairs: the other way round, and between two widths."""
    states, found = course_text.states(), {}
    ours, other = dictionaries.dictionary(w18.WIDTH), dictionaries.dictionary("other run")
    pairs = {
        "from the other run to ours": (other, ours, w18b.rebuild),
        "from 12,288 to 24,576 features": (dictionaries.dictionary(12288), ours, w18b.rebuild),
        "from our run to the other, scored on the same words": (ours, other, on_the_same_words),
    }
    for name, (one, two, function) in pairs.items():
        pair = w18b.compare(one, two, states)
        chosen = w18b.random_picks(pair, picks)
        scores = pair.scores(function, chosen)
        found[name] = {
            "share of features with a twin": pair.twin.float().mean().item(),
            "groups": w18b.groups(pair, chosen, scores),
        }
    return found


@torch.no_grad()
def experiment(
    layers: tuple[int, ...] = tuple(range(core.LAYERS)),
    texts: int = course_text.COUNT,
    picks: int = w18b.PICKS,
) -> dict:
    """Twins between the dictionaries of different layers."""
    runs = {layer: layer_dictionary(layer) for layer in layers}
    write = {layer: F.normalize(run.write, dim=1) for layer, run in runs.items()}
    counts = counts_in_every_layer(runs, texts)
    ours = F.normalize(dictionaries.dictionary(w18.WIDTH).write, dim=1)
    same = twins(w18.match(write[HOME], ours)[0], counts[HOME])
    elsewhere = {
        str(layer): twins(w18.match(write[HOME], write[layer])[0], counts[HOME])
        for layer in layers
        if layer != HOME
    }
    following = {
        f"{layer} to {layer + 1}": twins(
            w18.match(write[layer], write[layer + 1])[0], counts[layer]
        )
        for layer in layers
        if layer + 1 in runs
    }
    return {
        "words": texts * course_text.LENGTH,
        OURS: same,
        "from layer 8 to layer": elsewhere,
        "to the next layer": following,
        "other pairs": other_pairs(picks) if picks else {},
    }


def summary(result: dict) -> str:
    """The shares for both cutoffs, then the rebuilt features."""
    percent = w18.percent
    heads = [f"{kind}, above {cutoff}" for cutoff in CUTOFFS for kind in ("features", "firings")]
    lines = [
        "share with a twin in another dictionary",
        f"{'from the other run, layer 8, to':<34}" + "".join(f"{head:>21}" for head in heads),
    ]

    def row(name: str, found: dict) -> str:
        return f"  {name:<32}" + "".join(
            f"{percent(found[str(cutoff)][f'share of {kind}']):>21}"
            for cutoff in CUTOFFS
            for kind in ("features", "firings")
        )

    lines.append(row(OURS, result[OURS]))
    lines += [
        row(f"layer {name}", found) for name, found in result["from layer 8 to layer"].items()
    ]
    lines += ["from one layer to the next"]
    lines += [row(name, found) for name, found in result["to the next layer"].items()]
    for name, found in result["other pairs"].items():
        share = percent(found["share of features with a twin"])
        lines += [
            "",
            f"rebuilt {name} ({share} of features have a twin)",
            *w18b.table(found["groups"]),
            *w18b.shares(found["groups"]),
        ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """Twins of layer 8's features in the dictionaries of the other layers, and in our run."""
    cutoff, elsewhere = str(w18.CUTOFF), result["from layer 8 to layer"]
    across = sorted([int(layer) for layer in elsewhere])
    figure, axis = plt.subplots(figsize=(8.4, 4.7), layout="constrained")
    for kind, color, label in (
        ("share of features", core.BLUE, "count every\nfeature once"),
        ("share of firings", core.ORANGE, "count every\nfiring once"),
    ):
        heights = [elsewhere[str(layer)][cutoff][kind] for layer in across]
        for side in (True, False):  # the same layer has no such dictionary, so the line has a gap
            some = [(x, y) for x, y in zip(across, heights, strict=True) if (x < HOME) == side]
            if some:
                axis.plot(*zip(*some, strict=True), "o-", color=color, linewidth=2.4, markersize=7)
        height = result[OURS][cutoff][kind]
        axis.plot(HOME, height, "*", color=color, markersize=17)
        axis.annotate(
            w18.percent(height),
            (HOME, height),
            xytext=(11, 2),
            textcoords="offset points",
            color=color,
            fontweight="bold",
        )
        low = 0.02 if kind == "share of firings" else 0.1
        place = max(heights[-1], low)
        axis.text(across[-1] + 0.3, place, label, color=color, va="center", fontweight="bold")
    axis.annotate(
        "same layer, other run",
        (HOME, result[OURS][cutoff]["share of features"]),
        xytext=(-14, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        color=core.INK,
    )
    axis.set_xlim(across[0] - 0.4, across[-1] + 2.4)
    axis.set_ylim(-0.05, 0.8)
    axis.set_xticks(range(across[0], across[-1] + 1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.set_xlabel("Layer of the other dictionary", color=core.MUTED, x=0.42)
    axis.set_ylabel("Have a twin there", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "Where do the features of layer 8 have a twin?")


if __name__ == "__main__":
    core.command("W18_layers", experiment, summary, draw)
