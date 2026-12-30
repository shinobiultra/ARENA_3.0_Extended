"""W52: 46,080 runs of GPT-2 make a map, and 128 more test it.

A cell is one attention head at one word, `(layer, head, position)`. Its twin sentence has the
other number in the first noun: *The keys to the cabinet*, *The key to the cabinet*.
"""

from __future__ import annotations

import argparse
import itertools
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

NOUNS = [
    "key", "picture", "letter", "road", "door", "book", "song", "guard",
    "teacher", "window", "student", "engine", "ticket", "lawyer", "bridge", "problem",
]  # fmt: skip
LINKS = ["to", "near", "behind", "from"]
PLACES = ["cabinet", "house", "station", "garden", "office", "school", "hotel", "museum"]
# Positions 1 to 5, named after one of the sentences. Position 0 comes before the first word.
WORDS = ("The", "keys", "to", "the", "cabinet")
TO, LAST = 3, 5
CELLS = [(layer, head, p) for layer in range(12) for head in range(12) for p in range(1, 6)]
TOP = 5
EARLY = [(7, 4, LAST), (8, 5, LAST)]  # two of the five largest cells
CLIMB = 20  # how many heads at "to" we swap, one after another

Cell = tuple[int, int, int]


def patch_together(
    model, tokens: Tensor, donor: Sequence[Tensor], cells: Sequence[tuple[int, int, int]]
) -> Tensor:
    """Run the sentences once with all these cells swapped. Return the scores for the next word.

    A cell is `(layer, head, position)`, and `donor[layer]` holds the twins' head outputs as
    `[sentence, position, head, 64]`. Every other head computes its output from what reaches it.
    The result has shape `[sentence, vocabulary]`.
    """
    hooks = []
    try:
        for layer in {layer for layer, _, _ in cells}:
            chosen = [(head, position) for at, head, position in cells if at == layer]

            def swap(module, args, layer=layer, chosen=chosen):
                outputs = args[0].unflatten(-1, (12, 64)).clone()
                for head, position in chosen:
                    outputs[:, position, head] = donor[layer][:, position, head]
                return (outputs.flatten(-2),)

            hooks.append(model.transformer.h[layer].attn.c_proj.register_forward_pre_hook(swap))
        return model(tokens).logits[:, -1]
    finally:
        for hook in hooks:
            hook.remove()


def climb(
    cells: Sequence[tuple[int, int, int]], fall: Callable[[Sequence], float]
) -> tuple[list, list]:
    """Swap the first cell, then the first two together, and so on.

    `fall(some)` swaps `some` cells in one run, and returns how far the right verb's lead falls.
    Return two lists with one number per step: what these cells cost one at a time, added up, and
    what they cost together.
    """
    alone = [fall([cell]) for cell in cells]
    steps = range(1, len(cells) + 1)
    return [sum(alone[:count]) for count in steps], [fall(cells[:count]) for count in steps]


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
        outputs, hooks = [], []

        def keep(module, args):
            outputs.append(args[0].unflatten(-1, (12, 64)))

        try:
            for block in self.model.transformer.h:
                hooks.append(block.attn.c_proj.register_forward_pre_hook(keep))
            return outputs, self.score(self.model(tokens).logits[:, -1])
        finally:
            for hook in hooks:
                hook.remove()

    def by_noun(self, values: Tensor) -> list[float]:
        """The mean and its 95% interval. Sentences with the same noun count as one item."""
        nouns = torch.tensor(self.nouns)
        means = torch.stack([values[nouns == noun].mean() for noun in range(len(NOUNS))])
        return [values.mean().item(), *core.interval(means)]


@cache
def all_sentences() -> Sentences:
    return Sentences()


def sentences() -> Sentences:
    """Start here. If you stopped an earlier run, this also takes its hooks away."""
    core.clear_hooks()
    return all_sentences()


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


# The experiments


@cache
def current_map() -> dict:
    """The saved map, unless the command is using one it just made."""
    data = core.saved("W52_map")
    return data | {"effects": torch.tensor(data["effects"])}


def effects() -> Tensor:
    """The map: how far the lead falls if you swap one cell, `[layer, head, word]`."""
    return current_map()["effects"]


def ranked(position: int | None = None) -> list[Cell]:
    """All cells, or those at one position, the largest effect on the map first."""
    size = lambda cell: abs(effects()[cell[0], cell[1], cell[2] - 1].item())
    return sorted((c for c in CELLS if position in (None, c[2])), key=size, reverse=True)


def swap(
    patch_together: Callable[..., Tensor],
    cells: Sequence[Cell],
    donor: Sequence[Tensor] | None = None,
) -> dict:
    """Swap these cells in one run of all sentences. What does the map say, and what happens?"""
    row, _ = swap_with_changes(patch_together, cells, donor)
    return row


def swap_with_changes(
    patch_together: Callable[..., Tensor], cells: Sequence[Cell], donor: Sequence[Tensor] | None
) -> tuple[dict, Tensor]:
    """Keep the per-sentence changes from the same forward pass as the summary."""
    data = all_sentences()
    with torch.no_grad():
        scores = patch_together(data.model, data.tokens, donor or data.donor, list(cells))
    margin = data.score(scores)
    changes = data.margin - margin
    mean, low, high = data.by_noun(changes)
    row = {
        "cells": len(cells),
        "map": sum(effects()[layer, head, p - 1].item() for layer, head, p in cells),
        "together": mean,
        "interval": [low, high],
        "wrong verb": (margin < 0).double().mean().item(),
    }
    return row, changes


def hold(cells: Sequence[Cell]) -> list[Tensor]:
    """The twins' outputs, but these cells write what they wrote in the sentence itself."""
    data = all_sentences()
    held = [outputs.clone() for outputs in data.donor]
    for layer, head, position in cells:
        held[layer][:, position, head] = data.outputs[layer][:, position, head]
    return held


@core.cleans_up
def experiment(patch_together: Callable[..., Tensor] = patch_together) -> dict:
    """Test a map of single heads with two more runs of every sentence, and some controls."""
    data, measured, ranking = sentences(), current_map(), ranked()
    top = ranking[:TOP]
    rest = [cell for cell in CELLS if cell not in top]
    started = time.perf_counter()
    rows = {"the five": swap(patch_together, top), "the other 715": swap(patch_together, rest)}
    seconds = time.perf_counter() - started
    rows["all heads at “The”"] = swap(patch_together, [c for c in CELLS if c[2] == 1])
    strong = {(layer, head) for layer, head, _ in top}
    away = [cell for cell in CELLS if cell[:2] not in strong]  # these heads at no word at all
    rows["the 139 other heads"] = swap(patch_together, away)
    frozen, other_changes = swap_with_changes(patch_together, CELLS, hold(top))
    rows["the 715, five held"] = frozen | {
        name: rows["the other 715"][name] for name in ("cells", "map")
    }
    # The five again, but now the other 715 can't react to them.
    alone, five_changes = swap_with_changes(patch_together, CELLS, hold(rest))
    # The twin has the same last token. Swapping every head write at that token
    # reproduces its margin, so we can use the twin run already in the cache.
    gaps = (data.margin - data.other) - five_changes - other_changes
    chooser, others = random.Random(0), []
    for _ in range(8):  # other heads in the layers of the five, at the same words
        free = lambda at, p: [h for h in range(12) if (at, h, p) not in ranking[:20]]
        others.append([(at, chooser.choice(free(at, p)), p) for at, _, p in top])
    controls = [swap(patch_together, cells)["together"] for cells in others]
    kept = sum(outputs.numel() * outputs.element_size() for outputs in data.donor)
    return {
        "sentences": len(data.texts),
        "example": [data.texts[2], data.twins[2]],
        "right verb": (data.margin > 0).double().mean().item(),
        "wrong verb for the twin": (data.other < 0).double().mean().item(),
        "total": (data.margin - data.other).mean().item(),
        "top": [
            {"head": f"{at}.{head}", "word": WORDS[p - 1], "map": effects()[at, head, p - 1].item()}
            for at, head, p in ranking[: TOP + 1]
        ],
        "rows": rows,
        "the five, 715 held": alone | {name: rows["the five"][name] for name in ("cells", "map")},
        "all minus the two groups, per sentence": [gaps.min().item(), gaps.max().item()],
        "five other heads": controls,
        "map runs": measured["runs"],
        "map seconds": measured["seconds"],
        "two runs, seconds": seconds,
        "kept, MB": kept / 1e6,
        "kept for the last word only, MB": kept / 6 / 1e6,
    }


@core.cleans_up
def by_word(patch_together: Callable[..., Tensor] = patch_together) -> dict:
    """Swap all 144 heads at one word, for each of the five words."""
    rows = {
        word: swap(patch_together, [cell for cell in CELLS if cell[2] == position])
        for position, word in enumerate(WORDS, start=1)
    }
    # Swap the heads at "to" once more, but give some heads at "cabinet" their old outputs back.
    for name, cells in (("to, the five held", ranked()[:TOP]), ("to, 7.4 and 8.5 held", EARLY)):
        frozen = swap(patch_together, [*ranked(TO), *cells], hold(cells))
        rows[name] = frozen | {name: rows["to"][name] for name in ("cells", "map")}
    return rows


@core.cleans_up
def at_to(
    patch_together: Callable[..., Tensor] = patch_together,
    climb: Callable[..., tuple[list, list]] = climb,
) -> dict:
    """Swap the heads at "to" one after another, in the order of the map."""
    cells, runs = ranked(TO), itertools.count(1)

    def fall(some: Sequence[Cell]) -> float:
        if (run := next(runs)) % 10 == 0:
            print(f"{run} runs of all {len(all_sentences().tokens)} sentences", flush=True)
        return swap(patch_together, some)["together"]

    added, together = ([float(value) for value in part] for part in climb(cells[:CLIMB], fall))
    return {
        "heads": [f"{at}.{head}" for at, head, _ in cells[:CLIMB]],
        "added": added,
        "together": together,
        "all": swap(patch_together, cells),
    }


# What we print and draw


def table(rows: dict[str, dict]) -> list[str]:
    lines = [(f"{'':<22}{'cells':>6}{'map adds up to':>16}{'swapped together':>18}{'95% interval':>16}"
             f"{'wrong verb':>12}")]  # fmt: skip
    for name, row in rows.items():
        low, high = row["interval"]
        lines.append(
            f"{name:<22}{row['cells']:>6}{row['map']:>16.1f}{row['together']:>18.1f}"
            f"{f'{low:.1f} to {high:.1f}':>16}{100 * row['wrong verb']:>11.0f}%".replace(
                "-0.0", "0.0"
            )
        )
    return lines


def summary(result: dict) -> str:
    count = result["sentences"]
    low, high = min(result["five other heads"]), max(result["five other heads"])
    lines = [
        (
            f"{count} sentences like {result['example'][0]!r}. Swapping every head turns the verb "
            f"around and costs {result['total']:.1f} logits."
        ),
        (
            f"The map: {result['map runs']:,} runs, {result['map seconds']:.0f} s. "
            f"The first two rows: {2 * count} runs, {result['two runs, seconds']:.0f} s."
        ),
        "",
        *table(result["rows"]),
        "",
        f"Eight sets of five other heads at “cabinet”: {low:.1f} to {high:.1f}.",
        (
            f"The twins' head outputs take {result['kept, MB']:.0f} MB, or "
            f"{result['kept for the last word only, MB']:.0f} MB for the last word only."
        ),
    ]
    return "\n".join(lines).replace("-0.0", "0.0")


def word_summary(rows: dict) -> str:
    return "\n".join(table({f"all heads at “{word}”" if word in WORDS else word: row
                            for word, row in rows.items()}))  # fmt: skip


def climb_summary(result: dict) -> str:
    lines = [f"{'heads at “to”':<18}{'the last one':>14}{'added up':>10}{'together':>10}"]
    rows = zip(result["heads"], result["added"], result["together"], strict=True)
    lines += [
        f"the first {count:<8}{head:>14}{added:>10.1f}{together:>10.1f}"
        for count, (head, added, together) in enumerate(rows, start=1)
        if count <= 6 or count % 5 == 0
    ]
    whole = result["all"]
    return "\n".join([*lines, f"{'all 144':<32}{whole['map']:>10.1f}{whole['together']:>10.1f}"])


def draw(result: dict) -> Figure:
    """The map of single cells, and the heads at "to" swapped one after another."""
    cells = effects().flatten(0, 1).T
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(9.8, 4.2), width_ratios=(1.15, 1), layout="constrained"
    )
    five = [(12 * at + head, p - 1) for at, head, p in ranked()[:TOP]]
    for row, values in enumerate(cells.tolist()):
        colors = [core.INK if (x, row) in five else core.BLUE for x in range(144)]
        left.scatter(range(144), [row] * 144, s=[3 + 170 * abs(v) for v in values], c=colors)
    for place in range(0, 145, 12):
        left.axvline(place - 0.5, color=core.GRID, linewidth=0.8, zorder=0)
    left.text(112, 3.55, "the five largest", color=core.INK, ha="center", fontweight="bold")
    left.set_yticks(range(5), WORDS)
    left.set_ylim(4.6, -0.6)
    left.set_xticks([12 * layer + 5.5 for layer in range(0, 12, 2)], range(0, 12, 2))
    left.set_xlabel("Layer, with 12 heads each", color=core.MUTED)
    left.set_title("The map: dot size is the effect of one head", loc="left", fontsize=10.5)
    core.style(left, grid="")
    left.tick_params(axis="y", colors=core.INK, labelsize=11)
    count, whole = range(len(result["added"]) + 1), result["all"]["together"]
    right.axhline(whole, color=core.MUTED, linewidth=1, linestyle="--")
    right.text(0.2, whole + 0.06, "all 144 heads at “to”", color=core.MUTED, va="bottom")
    for values, color, label in (
        (result["together"], core.ORANGE, "swapped together"),
        (result["added"], core.BLUE, "one at a time,\nadded up"),
    ):
        right.plot(count, [0, *values], "o-", color=color, linewidth=2.2, markersize=5)
        right.annotate(label, (count[-1], values[-1]), (6, 0), textcoords="offset points",
                       color=color, va="center")  # fmt: skip
    right.set_xlim(0, len(count) + 5.5)
    right.set_ylim(0, 3.7)
    right.set_yticks(range(4))
    right.set_xticks(range(0, len(count), 5))
    right.set_xlabel("Heads swapped at “to”, the largest on the map first", color=core.MUTED)
    right.set_ylabel("The right verb's lead falls by (logits)", color=core.MUTED)
    core.style(right, grid="y")
    return core.titled(figure, "One at a time, the heads at “to” look useless")


# Check your functions


@core.cleans_up
@torch.no_grad()
def check(patch_together: Callable[..., Tensor]) -> None:
    data = all_sentences()
    model, tokens = data.model, data.tokens[:6]
    donor = [outputs[:6].clone() for outputs in data.donor]
    plain = model(tokens).logits[:, -1]
    # In any order, as on the map. One of the heads is there at two words.
    cells = [(7, 4, 5), (3, 7, 3), (4, 3, 3), (10, 9, 5), (7, 1, 2), (4, 3, 4), (7, 9, 5)]
    answer = patch_together(model, tokens, donor, list(cells))
    assert answer.shape == plain.shape, "Return the last word's scores, [sentence, vocabulary]."
    answer = answer.to(plain.dtype)
    after = model(tokens).logits[:, -1]
    assert not core.clear_hooks() and torch.allclose(after, plain, atol=1e-3), (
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
    print("patch_together passes all checks.")


def check_climb(climb: Callable[..., tuple[list, list]]) -> None:
    cells = [(layer, 0, TO) for layer in (3, 0, 4, 1, 2)]
    worth = dict(zip(cells, (0.5, -0.2, 0.4, 0.1, 0.3), strict=True))

    def fall(some: Sequence[Cell]) -> float:
        assert isinstance(some, (list, tuple)) and all(cell in worth for cell in some), (
            "Give `fall` a list of cells. For a single one, that's `[cell]`."
        )
        pairs = itertools.combinations(some, 2)  # every pair adds something of its own
        return sum(worth[cell] for cell in some) + sum(0.3 * abs(a[0] - b[0]) for a, b in pairs)

    answer = [list(part) for part in climb(list(cells), fall)]
    assert [len(part) for part in answer] == [len(cells)] * 2, (
        "Return two lists with one number per step: added up, and together."
    )
    added, together = ([float(value) for value in part] for part in answer)
    parts = [sum(list(worth.values())[:count]) for count in range(1, 6)]
    wanted = [fall(cells[:count]) for count in range(1, 6)]
    near = lambda one, other: all(abs(a - b) < 1e-6 for a, b in zip(one, other, strict=True))
    in_order = [sum(worth[cell] for cell in sorted(cells)[:count]) for count in range(1, 6)]
    assert not near(added, in_order), "Swap the cells in the order in which you get them."
    assert not near(added, wanted) or not near(together, parts), "The two lists changed places."
    assert not near(added, list(worth.values())), "Add up the single effects as you go."
    assert near(added, parts), "First list: the sum of what the first cells do one at a time."
    assert near(together, wanted), "Second list: swap the first cells in one run, with `fall`."
    print("climb passes all checks.")


def by_hand(
    tokens: Tensor, donor: Sequence[Tensor], cells: Sequence[Cell], place: int | slice = -1
) -> Tensor:
    """The same run without hooks, for the checks. Return the scores at one place, or at some."""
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
    return core.next_word(resid[:, place])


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
BROKEN_RUN = "print(w52.summary(w52.experiment(leaves_hooks)))"
STEPS = [
    core.Step(
        write=("patch_together",),
        run="""
w52.check(patch_together)
print(w52.summary(w52.experiment(patch_together)))
""",
    ),
    core.Step(run="print(w52.word_summary(w52.by_word(patch_together)))"),
    core.Step(
        write=("climb",),
        run="""
w52.check_climb(climb)
result = w52.at_to(patch_together, climb)
w52.draw(result)
print(w52.climb_summary(result))
""",
    ),
]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=experiment.__doc__, allow_abbrev=False)
    parser.add_argument("--map", action="store_true", help="draw the whole map again, 46,080 runs")
    parser.add_argument("--by-word", action="store_true", help="swap all heads at one word")
    parser.add_argument("--climb", action="store_true", help="swap more and more heads at 'to'")
    parser.add_argument("--save", action="store_true", help="update the saved results and figure")
    options = parser.parse_args(argv)
    if options.map:
        new = core.readable(single_map())
        grid = torch.tensor(new["effects"])
        gap = (grid - effects()).abs().max().item()
        print(f"{new['runs']:,} runs, {new['seconds']:.0f} s. No cell differs from the saved map "
              f"by more than {gap:.4f} logits.")  # fmt: skip
        if options.save:
            text = json.dumps(new, separators=(", ", ": ")) + "\n"
            (core.HERE / "results" / "W52_map.json").write_text(text, encoding="utf-8")
        current_map().update(new, effects=grid)
    try:
        report(options)
    finally:
        if options.map:
            current_map.cache_clear()


def report(options: argparse.Namespace) -> None:
    everything = not (options.by_word or options.climb) or options.save
    parts = {}
    if everything:
        parts["map"] = core.readable(experiment())
        print(summary(parts["map"]))
    if options.by_word or options.save:
        parts["words"] = core.readable(by_word())
        print(word_summary(parts["words"]))
    if options.climb or options.save:
        parts["climb"] = core.readable(at_to())
        print(climb_summary(parts["climb"]))
    if options.save:
        text = json.dumps(parts, indent=1) + "\n"
        (core.HERE / "results" / "W52.json").write_text(text, encoding="utf-8")
        plt.switch_backend("Agg")
        draw(parts["climb"]).savefig(core.HERE / "figures" / "W52.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
