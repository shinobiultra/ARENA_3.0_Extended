"""W52: 46,080 runs of GPT-2 make a map, and 128 more test it.

A cell is one attention head at one word, `(layer, head, position)`. Its twin sentence has the
other number in the first noun: *The keys to the cabinet*, *The key to the cabinet*.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Callable, Sequence
from functools import cache

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import common as core

NOUNS = (
    "key picture letter road door book song guard "
    "teacher window student engine ticket lawyer bridge problem"
).split()
LINKS = "to near behind from".split()
PLACES = "cabinet house station garden office school hotel museum".split()
WORDS = ("The", "noun", "link", "the", "place")  # positions 1 to 5, after GPT-2's start token
NOUN, LINK, LAST = 2, 3, 5
CELLS = [(layer, head, p) for layer in range(12) for head in range(12) for p in range(1, 6)]
TOP = 5

Cell = tuple[int, int, int]


def patch_together(model, tokens: Tensor, donor: Sequence[Tensor], cells: Sequence[Cell]) -> Tensor:
    """Run the sentences once with all these cells swapped. Return the scores for the next word.

    A cell is `(layer, head, position)`, and `donor[layer]` holds the twins' head outputs as
    `[sentence, position, head, 64]`. Every other head computes its output from what reaches it.
    The result has shape `[sentence, vocabulary]`.
    """
    hooks = []
    for layer in {layer for layer, _, _ in cells}:
        chosen = [(head, position) for at, head, position in cells if at == layer]

        def swap(module, args, layer=layer, chosen=chosen):
            outputs = args[0].unflatten(-1, (12, 64)).clone()
            for head, position in chosen:
                outputs[:, position, head] = donor[layer][:, position, head]
            return (outputs.flatten(-2),)

        hooks.append(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(swap))
    try:
        return model(tokens).logits[:, -1]
    finally:
        for hook in hooks:
            hook.remove()


# The sentences


class Sentences:
    """64 sentences, their twins, and what GPT-2's heads write in both."""

    def __init__(self) -> None:
        _, self.model = core.load()
        clean, twin, self.nouns, plural = [], [], [], []
        for i, noun in enumerate(NOUNS):
            for many in (0, 1):
                for others in (0, 1):
                    link = LINKS[(i + 2 * many + others) % 4]
                    place = PLACES[(i + i // 8 + 3 * many) % 8] + "s" * others
                    for texts, number in ((clean, many), (twin, 1 - many)):
                        texts.append(f"The {noun}{'s' * number} {link} the {place}")
                    self.nouns.append(i)
                    plural.append(many)
        self.texts, self.twins = clean, twin
        self.tokens = torch.tensor([core.tokens(text) for text in clean])
        self.verbs = [core.tokens(f" {verb}", start=False)[0] for verb in ("is", "are")]
        self.plural = torch.tensor(plural)
        self.outputs, self.margin = self.run(self.tokens)
        self.donor, self.other = self.run(torch.tensor([core.tokens(text) for text in twin]))

    def score(self, scores: Tensor) -> Tensor:
        """How far the right verb is ahead of the wrong one, for each sentence."""
        singular, plural = scores[:, self.verbs].T
        return torch.where(self.plural == 1, plural - singular, singular - plural)

    @torch.no_grad()
    def run(self, tokens: Tensor) -> tuple[list[Tensor], Tensor]:
        outputs = []

        def keep(module, args):
            outputs.append(args[0].unflatten(-1, (12, 64)))

        hooks = [b.attn.c_proj.register_forward_pre_hook(keep) for b in self.model.transformer.h]
        margin = self.score(self.model(tokens).logits[:, -1])
        for hook in hooks:
            hook.remove()
        return outputs, margin

    def by_noun(self, values: Tensor) -> list[float]:
        """The mean and its 95% interval. Sentences with the same noun count as one item."""
        nouns = torch.tensor(self.nouns)
        means = torch.stack([values[nouns == noun].mean() for noun in range(len(NOUNS))])
        return [values.mean().item(), *core.interval(means)]


@cache
def sentences() -> Sentences:
    return Sentences()


@torch.no_grad()
def single_map(at_once: int = 4) -> dict:
    """Swap one cell at a time, for all 720 cells. This takes several minutes on a CPU.

    Nothing changes before the swapped head, so every run starts at its layer.
    """
    data, started = sentences(), time.perf_counter()
    model, count = data.model, len(data.tokens)
    effects = torch.zeros(12, 12, 6)
    inputs, resid = [], core.embed(data.tokens)
    for layer in range(12):
        inputs.append(resid)
        resid, _ = core.run_block(layer, resid)
    head_weights = model.lm_head.weight[data.verbs].T
    for layer in range(12):
        cells = [(head, position) for position in range(1, 6) for head in range(12)]
        for first in range(0, len(cells), at_once):
            batch = cells[first : first + at_once]
            resid = inputs[layer].repeat(len(batch), 1, 1)
            outputs = data.outputs[layer].repeat(len(batch), 1, 1, 1)
            for i, (head, position) in enumerate(batch):
                rows = slice(i * count, (i + 1) * count)
                outputs[rows, position, head] = data.donor[layer][:, position, head]
            block = model.transformer.h[layer]
            resid = resid + block.attn.c_proj(outputs.flatten(-2))
            resid = resid + block.mlp(block.ln_2(resid))
            for later in range(layer + 1, 12):
                resid, _ = core.run_block(later, resid)
            singular, plural = (model.transformer.ln_f(resid[:, -1]) @ head_weights).T
            sign = (2 * data.plural - 1).repeat(len(batch))
            margins = ((plural - singular) * sign).view(len(batch), count)
            for i, (head, position) in enumerate(batch):
                effects[layer, head, position] = (data.margin - margins[i]).mean()
    return {
        "runs": count * 12 * 12 * 5,
        "seconds": time.perf_counter() - started,
        "effects": effects[:, :, 1:].tolist(),
    }


# The experiment


@torch.no_grad()
def experiment(patch_together: Callable[..., Tensor] = patch_together) -> dict:
    """Test a map of single heads with two more runs of every sentence."""
    data, saved = sentences(), core.saved("W52_map")
    effects = torch.tensor(saved["effects"])

    def map_says(cells: Sequence[Cell]) -> float:
        return sum(effects[layer, head, position - 1].item() for layer, head, position in cells)

    def together(cells: Sequence[Cell], donor: Sequence[Tensor] = data.donor) -> dict:
        scores = patch_together(data.model, data.tokens, donor, cells)
        margin = data.score(scores)
        mean, low, high = data.by_noun(data.margin - margin)
        wrong = (margin < 0).double().mean().item()
        return {
            "cells": len(cells),
            "map": map_says(cells),
            "together": mean,
            "interval": [low, high],
            "wrong verb": wrong,
        }

    size = lambda cell: abs(effects[cell[0], cell[1], cell[2] - 1].item())  # noqa: E731
    ranked = sorted(CELLS, key=size, reverse=True)
    top = ranked[:TOP]
    started = time.perf_counter()
    two = {
        "the five": together(top),
        "everything else": together([cell for cell in CELLS if cell not in top]),
    }
    seconds = time.perf_counter() - started
    at_word = {
        word: together([cell for cell in CELLS if cell[2] == position])
        for position, word in enumerate(WORDS, start=1)
    }
    # Swap the heads at the word after the noun, and give the five their own old outputs back.
    held = [outputs.clone() for outputs in data.donor]
    for layer, head, position in top:
        held[layer][:, position, head] = data.outputs[layer][:, position, head]
    link = [cell for cell in CELLS if cell[2] == LINK]
    chooser = random.Random(0)
    others = [
        [(at, chooser.choice([h for h in range(12) if (at, h, p) not in ranked[:20]]), p)]
        for _ in range(8)
        for at, _, p in top
    ]
    controls = [
        together([cell for group in others[i : i + TOP] for cell in group])["together"]
        for i in range(0, len(others), TOP)
    ]
    largest = [cell for cell in ranked if cell in link][:TOP]
    at_the_link = {
        "at the link": [f"{at}.{head}" for at, head, _ in largest],
        "the five largest at the link": together(largest),
        "the others at the link": together([cell for cell in link if cell not in largest]),
        "at the link, the five held": together(link + top, held)["together"],
    }
    for block in data.model.transformer.h:  # in case your function left a hook behind
        block.attn.c_proj._forward_pre_hooks.clear()
    kept = sum(outputs.numel() * outputs.element_size() for outputs in data.donor)
    return {
        "sentences": len(data.texts),
        "example": [data.texts[2], data.twins[2]],
        "right verb": (data.margin > 0).double().mean().item(),
        "wrong verb for the twin": (data.other < 0).double().mean().item(),
        "total": (data.margin - data.other).mean().item(),
        "top": [
            {"head": f"{at}.{head}", "word": WORDS[p - 1], "map": effects[at, head, p - 1].item()}
            for at, head, p in ranked[: TOP + 1]
        ],
        "two runs": two,
        "at each word": at_word,
        **at_the_link,
        "five other heads": controls,
        "map runs": saved["runs"],
        "map seconds": saved["seconds"],
        "two runs, seconds": seconds,
        "kept, MB": kept / 1e6,
        "kept for the last word only, MB": kept / 6 / 1e6,
    }


# What we print and draw


def summary(result: dict) -> str:
    count = result["sentences"]
    lines = [
        f"{count} sentences like {result['example'][0]!r}. Swapping every head turns the verb "
        f"around and costs {result['total']:.1f} logits.",
        f"The map: {result['map runs']:,} runs, {result['map seconds']:.0f} s. "
        f"The two checks: {2 * count} runs, {result['two runs, seconds']:.0f} s.",
        "",
        f"{'':<22}{'cells':>6}{'map adds up to':>16}{'swapped together':>18}{'95% interval':>16}"
        f"{'wrong verb':>12}",
    ]
    rows = {**result["two runs"]}
    rows |= {f"all heads at “{word}”": row for word, row in result["at each word"].items()}
    for name, row in rows.items():
        low, high = row["interval"]
        lines.append(
            f"{name:<22}{row['cells']:>6}{row['map']:>16.1f}{row['together']:>18.1f}"
            f"{f'{low:.1f} to {high:.1f}':>16}{100 * row['wrong verb']:>11.0f}%"
        )
    low, high = min(result["five other heads"]), max(result["five other heads"])
    lines += [
        "",
        f"The heads at “link” again, with the five held at their old outputs: "
        f"{result['at the link, the five held']:.1f}.",
        f"Five other heads in the same layers, at the last word: {low:.1f} to {high:.1f}.",
        f"The twins' head outputs take {result['kept, MB']:.0f} MB, or "
        f"{result['kept for the last word only, MB']:.0f} MB for the last word only.",
    ]
    return "\n".join(lines).replace("-0.0", "0.0")


def draw(result: dict) -> Figure:
    """The map of single cells, and what happens when they are swapped together."""
    effects = torch.tensor(core.saved("W52_map")["effects"]).flatten(0, 1).T
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9.8, 4.2), width_ratios=(1.25, 1), layout="constrained"
    )
    for row, values in enumerate(effects.tolist()):
        colors = [core.INK if value > 0.4 else core.BLUE for value in values]
        left.scatter(range(144), [row] * 144, s=[3 + 170 * abs(v) for v in values], c=colors)
    for place in range(0, 145, 12):
        left.axvline(place - 0.5, color=core.GRID, linewidth=0.8, zorder=0)
    left.set_yticks(range(5), ["The", "keys", "to", "the", "cabinet"])
    left.set_ylim(4.6, -0.6)
    left.set_xticks([12 * layer + 5.5 for layer in range(0, 12, 2)], range(0, 12, 2))
    left.set_xlabel("Layer, with 12 heads each", color=core.MUTED)
    left.set_title("One head at a time: dot size is its effect", loc="left", fontsize=10.5)
    core.style(left, grid="")
    left.tick_params(axis="y", colors=core.INK, labelsize=11)
    rows = {
        "the five\nlargest": result["two runs"]["the five"],
        "everything\nelse": result["two runs"]["everything else"],
        "only the heads\nat “to”": result["at each word"]["link"],
    }
    for x, row in enumerate(rows.values()):
        low, high = row["interval"]
        bars = ((-0.2, row["map"], core.BLUE), (0.2, row["together"], core.ORANGE))
        for shift, value, color in bars:
            right.bar(x + shift, value, 0.36, color=color)
            label = f"{value:.1f}"
            right.text(x + shift, 0.12, label, ha="center", color="white", fontweight="bold")
        error = [[row["together"] - low], [high - row["together"]]]
        right.errorbar(x + 0.2, row["together"], yerr=error, color=core.INK, linewidth=1.2)
    right.axhline(result["total"], color=core.MUTED, linewidth=1, linestyle="--")
    right.text(2.45, result["total"] + 0.12, "every head", ha="right", color=core.MUTED)
    right.bar(0, 0, color=core.BLUE, label="single effects, added up")
    right.bar(0, 0, color=core.ORANGE, label="swapped together")
    right.set_ylim(0, 9.6)
    right.set_xticks(range(3), rows)
    right.set_ylabel("The right verb's lead falls by (logits)", color=core.MUTED)
    right.legend(frameon=False, loc="upper right", labelcolor=core.INK)
    core.style(right, grid="y")
    right.tick_params(axis="x", colors=core.INK)
    return core.titled(figure, "One at a time, the heads at “to” look useless")


# Check your function


@torch.no_grad()
def check(patch_together: Callable[..., Tensor]) -> None:
    data = sentences()
    model, tokens = data.model, data.tokens[:6]
    donor = [outputs[:6].clone() for outputs in data.donor]
    plain = model(tokens).logits[:, -1]
    cells = [(3, 7, 3), (7, 4, 5), (7, 1, 2), (7, 9, 5), (10, 9, 5)]
    answer = patch_together(model, tokens, donor, cells)
    assert answer.shape == plain.shape, "Return the last word's scores, [sentence, vocabulary]."
    after = model(tokens).logits[:, -1]
    left_behind = [b.attn.c_proj for b in model.transformer.h if b.attn.c_proj._forward_pre_hooks]
    for module in left_behind:
        module._forward_pre_hooks.clear()
    assert not left_behind and torch.allclose(after, plain, atol=1e-3), (
        "GPT-2 is still changed after your run. Remove your hooks."
    )
    for given, kept in zip(donor, data.donor, strict=True):
        assert_close(given, kept[:6], msg="Your function changed `donor`.")
    wanted = by_hand(tokens, donor, cells)
    first = by_hand(tokens, donor, cells[:1])
    assert not torch.allclose(answer, plain, atol=1e-2), "Nothing changed. Does your hook return?"
    assert not torch.allclose(answer, by_hand(tokens, donor, cells[-1:]), atol=1e-2), (
        "Only the last cell was swapped. Swap all of them in the same run."
    )
    assert not torch.allclose(answer, first, atol=1e-2), (
        "Only the first cell was swapped. Swap all of them in the same run."
    )
    added = plain + sum(by_hand(tokens, donor, [cell]) - plain for cell in cells)
    assert not torch.allclose(answer, added, atol=1e-2), (
        "This adds up single swaps. Swap all the cells in one run."
    )
    frozen = [(at, h, p) for at in range(12) for h in range(12) for p in range(1, 6)]
    rest = [cell for cell in frozen if cell not in cells]
    clean = [outputs[:6].clone() for outputs in data.outputs]
    for at, head, position in cells:
        clean[at][:, position, head] = donor[at][:, position, head]
    assert not torch.allclose(answer, by_hand(tokens, clean, cells + rest), atol=1e-2), (
        "Let the other heads compute their own outputs. Don't hold them at their old values."
    )
    assert_close(answer, wanted, atol=5e-3, rtol=1e-3, msg="Swap exactly the cells on the list.")


def by_hand(tokens: Tensor, donor: Sequence[Tensor], cells: Sequence[Cell]) -> Tensor:
    """The same run without hooks, for the check."""
    _, model = core.load()
    resid = core.embed(tokens)
    for layer, block in enumerate(model.transformer.h):
        query, key, value = (
            part.unflatten(-1, (12, 64)).transpose(1, 2)
            for part in block.attn.c_attn(block.ln_1(resid)).split(768, dim=-1)
        )
        outputs = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        outputs = outputs.transpose(1, 2).clone()
        for at, head, position in cells:
            if at == layer:
                outputs[:, position, head] = donor[at][:, position, head]
        resid = resid + block.attn.c_proj(outputs.flatten(-2))
        resid = resid + block.mlp(block.ln_2(resid))
    return core.next_word(resid[:, -1])


BROKEN = '''
def leaves_hooks(model, tokens, donor, cells):
    for layer in {layer for layer, _, _ in cells}:
        chosen = [(head, position) for at, head, position in cells if at == layer]

        def swap(module, args, layer=layer, chosen=chosen):
            outputs = args[0].unflatten(-1, (12, 64)).clone()
            for head, position in chosen:
                outputs[:, position, head] = donor[layer][:, position, head]
            return (outputs.flatten(-2),)

        model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(swap)
    return model(tokens).logits[:, -1]
'''
BROKEN_RUN = "show(w52, w52.experiment(leaves_hooks))"
STEPS = [
    core.Step(
        write=("patch_together",),
        run="""
w52.check(patch_together)
show(w52, w52.experiment(patch_together))
""",
    )
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--map", action="store_true")
    options, rest = parser.parse_known_args()
    if options.map:
        text = json.dumps(core.readable(single_map()), separators=(", ", ": ")) + "\n"
        (core.HERE / "results" / "W52_map.json").write_text(text, encoding="utf-8")
    core.command("W52", experiment, summary, draw, rest)
