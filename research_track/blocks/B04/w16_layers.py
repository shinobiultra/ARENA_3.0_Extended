"""W16 in all twelve layers: the copy against three pushes, and against GPT-2's own earlier states.

This run takes about 15 minutes, so it isn't in the notebook. Besides the files that the guide
lists, it needs the dictionaries of GPT-2's other layers, once (about 1.7 GB):

    hf download jbloom/GPT2-Small-SAEs-Reformatted --include "*/sae_weights.safetensors" \
        --revision 57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9

All twelve come from one recipe. The one for layer 8 is the "other run" of W18, not the dictionary
that the exercises of W16 use.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import course_text, w16, w16b
from . import gpt2_core as core
from . import gpt2_dictionary as dictionaries

LAYERS = tuple(range(core.LAYERS))
CLOSE_LOOK = 3  # the layer where we take out several numbers of directions
EARLIER = (1, 2, 3)  # blocks
WITHOUT_WIDEST = w16b.WIDEST.format(w16b.MAIN)


def layer_dictionary(layer: int) -> dictionaries.Dictionary:
    """A dictionary with 24,576 features for GPT-2's state after `layer` blocks."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    repo, revision = dictionaries.OTHER_RUN
    path = hf_hub_download(
        repo,
        f"blocks.{layer}.hook_resid_pre/sae_weights.safetensors",
        revision=revision,
        local_files_only=True,
    )
    weights = load_file(path)
    return dictionaries.Dictionary(
        weights["W_enc"].T.contiguous(), weights["b_enc"], weights["W_dec"], weights["b_dec"]
    )


def every_state(tokens: Tensor) -> list[Tensor]:
    """The centered states after 0 to 12 blocks, each `[text, position, 768]`."""
    kept = [core.embed(tokens)]
    for index in range(core.LAYERS):
        kept.append(core.run_block(index, kept[-1])[0])
    return [dictionaries.centered(resid) for resid in kept]


def finish(states: Tensor, layer: int) -> Tensor:
    """Send states after `layer` blocks through the rest. Returns `[text, position, vocabulary]`."""
    for index in range(layer, core.LAYERS):
        states, _ = core.run_block(index, states)
    return core.lens(states)


class Damage:
    """How far stand-ins for one layer's states move GPT-2's predictions, one number per text."""

    def __init__(self, states: Tensor, layer: int) -> None:
        self.states, self.layer = states, layer
        self.own = finish(states, layer)[:, 1:].log_softmax(-1)

    def __call__(self, new: Tensor) -> Tensor:
        logits = finish(w16.with_start(self.states, new), self.layer)[:, 1:]
        return (self.own.exp() * (self.own - logits.log_softmax(-1))).sum(-1).mean(1)


def one_layer(layer: int, states: list[Tensor], texts: int) -> dict:
    here, elsewhere = states[layer][:texts], states[layer][texts:, 1:].flatten(0, 1)
    words, damage, found = here[:, 1:], Damage(here, layer), layer_dictionary(layer)
    codes = found.encode(words)
    copy = found.decode(codes)
    from_copy = damage(copy)
    counts = w16b.COUNTS if layer == CLOSE_LOOK else (w16b.MAIN,)
    size = (words.shape[0], words.shape[1])
    made = w16b.pushes(w16b.natural_noise, elsewhere, size, counts)
    pushed = {w16.USUAL: w16.usual_control(words, copy, made[w16b.EVEN])}
    pushed |= {name: w16.copy_and_control(words, *found, noise)[1] for name, noise in made.items()}
    widest = w16b.widest_directions(elsewhere, w16b.MAIN)
    return {
        "active features": (codes > 0).float().sum(-1).mean().item(),
        "copy": w16.average(from_copy),
        "copy over push": {
            name: w16b.ratio(from_copy, damage(push)) for name, push in pushed.items()
        },
        "share along the widest": {
            "copy": w16b.share_along(copy - words, widest),
            w16b.NATURAL: w16b.share_along(pushed[w16b.NATURAL] - words, widest),
        },
        "state from so many blocks earlier": {
            str(back): w16.average(damage(states[layer - back][:texts, 1:]))
            for back in EARLIER
            if back <= layer
        },
    }


@torch.no_grad()
def experiment(layers: tuple[int, ...] = LAYERS, texts: int = 12) -> dict:
    """The comparisons of both exercises in every layer, with that layer's own dictionary."""
    states = every_state(course_text.windows(2 * texts))
    return {
        "texts": texts,
        "layers": {str(layer): one_layer(layer, states, texts) for layer in layers},
    }


def cell(row: dict) -> str:
    low, high = row["interval"]
    return f"{row['mean']:.2f} [{low:.2f}, {high:.2f}]"


def summary(result: dict) -> str:
    """The copy's damage over that of each push, then the damage of earlier states."""
    layers = result["layers"]
    names = (w16.USUAL, w16b.EVEN, w16b.NATURAL, WITHOUT_WIDEST, w16b.ANYWHERE.format(w16b.MAIN))
    titles = ("same distance", "even noise", "natural noise", "no widest", "no random")
    lines = [
        "the copy's damage over the damage of a push (95% intervals over texts)",
        f"{'after':>5}{'copy':>7}" + "".join(f"{title:>20}" for title in titles),
    ]
    for layer, row in layers.items():
        lines.append(
            f"{layer:>5}{row['copy']['mean']:>7.3f}"
            + "".join(f"{cell(row['copy over push'][name]):>20}" for name in names)
        )
    lines.append(f"(the last two: natural noise without {w16b.MAIN} directions)")
    if str(CLOSE_LOOK) in layers:
        lines += ["", f"after {CLOSE_LOOK} blocks, natural noise without so many directions"]
        over = layers[str(CLOSE_LOOK)]["copy over push"]
        lines += [
            f"  {count:>3} widest {cell(over[w16b.WIDEST.format(count)]):<22}"
            f"random {cell(over[w16b.ANYWHERE.format(count)])}"
            for count in w16b.COUNTS
        ]
    lines += [
        "",
        f"share of the change along the {w16b.MAIN} widest directions, and damage of earlier states",
        f"{'after':>5}{'copy':>7}{'natural':>9}"
        + "".join(f"{f'{back} earlier':>12}" for back in EARLIER),
    ]
    for layer, row in layers.items():
        share, earlier = row["share along the widest"], row["state from so many blocks earlier"]
        lines.append(
            f"{layer:>5}{100 * share['copy']:>6.0f}%{100 * share[w16b.NATURAL]:>8.0f}%"
            + "".join(f"{one['mean']:>12.3f}" for one in earlier.values())
        )
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """One line per kind of push. Above 1 the copy does more damage, below 1 the push does."""
    layers = result["layers"]
    across = [int(layer) for layer in layers]
    looks = {
        w16.USUAL: (core.MUTED, "-", "same distance"),
        w16b.EVEN: (core.BLUE, "-", "and same length,\neven noise"),
        WITHOUT_WIDEST: (
            core.AQUA,
            (0, (3, 2)),
            f"natural noise without\nits {w16b.MAIN} widest directions",
        ),
        w16b.NATURAL: (core.AQUA, "-", "natural noise"),
    }
    figure, axis = plt.subplots(figsize=(8.6, 5), layout="constrained")
    axis.plot([across[0] - 0.4, across[-1] + 0.15], [1, 1], color=core.INK, linewidth=1)
    ends = {}
    for name, (color, style, label) in looks.items():
        rows = [row["copy over push"][name] for row in layers.values()]
        heights = [row["mean"] for row in rows]
        if style == "-":
            low, high = zip(*(row["interval"] for row in rows), strict=True)
            axis.fill_between(across, low, high, color=color, alpha=0.13, linewidth=0)
        axis.plot(across, heights, "o", linestyle=style, color=color, linewidth=2.2, markersize=5)
        ends[label] = (torch.tensor(heights[-1]).log2().item(), color)
    places = w16b.apart([height for height, _ in ends.values()], 0.42)
    for (label, (_, color)), place in zip(ends.items(), places, strict=True):
        axis.text(across[-1] + 0.3, 2**place, label, color=color, va="center", fontweight="bold")
    axis.set_yscale("log", base=2)
    axis.set_yticks([0.5, 1, 2, 4], ["half", "the same", "2 times", "4 times"])
    axis.minorticks_off()
    axis.set_xticks(across)
    axis.set_xlim(across[0] - 0.4, across[-1] + 4)
    axis.set_xlabel("Blocks that ran before the copy", color=core.MUTED, x=0.4)
    axis.set_ylabel("The copy's damage, compared with a push", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "The dictionary's copy against four kinds of push, in every layer")


if __name__ == "__main__":
    core.command("W16_layers", experiment, summary, draw)
