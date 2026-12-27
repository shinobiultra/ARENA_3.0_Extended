"""W24, second exercise: which end of the edge changed when we changed the sentence?

An edge has a sender, a head that writes something, and a reader, a head whose query reads it. We let
the sender speak in one sentence and the reader listen in another.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor

from . import decoders, w21b
from . import gpt2_circuits as gpt2
from . import gpt2_core as core

Head = tuple[int, int]
Write = Callable[[str, list[gpt2.Item]], Tensor]
Margin = Callable[[str, list[gpt2.Item], Tensor], Tensor]
Cross = Callable[..., dict[tuple[str, str], Tensor]]

# `w24_models` finds the reader and the sender in SmolLM2, on other prompts than we test here.
READER: dict[str, Head] = {"GPT-2": gpt2.NAME_MOVER, "SmolLM2": (23, 7)}
SENDER: dict[str, Head] = {"GPT-2": (8, 6), "SmolLM2": (20, 0)}
SENTENCES = {"paper": gpt2.PAPER, "new": gpt2.NEW}
TITLES = {"paper": "the paper's sentence", "new": "the new sentence"}
COUNT = 64


def cross_edge(
    items: list[gpt2.Item],
    sentences: Sequence[str],
    write: Callable[[str, list[gpt2.Item]], Tensor],
    margin: Callable[[str, list[gpt2.Item], Tensor], Tensor],
) -> dict[tuple[str, str], Tensor]:
    """Measure one edge for every pair of a sending and a receiving sentence. The change should hold
    what the sender says about the repeated name in the sending sentence, and nothing else that
    depends on the sentence. The reader gets it in the receiving sentence, in the unedited prompt.
    The names, places and objects are the same everywhere, and a donor is its prompt with the other
    name repeated. Return a dictionary. Its keys are `(sending, receiving)`, and its values hold the
    shift of the margin for each prompt.

    `write(sentence, items)` returns what the sender writes at the last word of each text,
    `[prompt, width]`. `margin(sentence, items, change)` returns the margins, `[prompt]`, after
    `change` was added to what the reader's query reads. A change of zeros edits nothing.
    `gpt2.repeat_other_name(item)` turns an item into its donor.
    """
    donors = [gpt2.repeat_other_name(item) for item in items]
    shifts = {}
    for sending in sentences:
        change = write(sending, donors) - write(sending, items)
        for receiving in sentences:
            before = margin(receiving, items, torch.zeros_like(change))
            shifts[sending, receiving] = margin(receiving, items, change) - before
    return shifts


# Two models


class GPT2Edge:
    """GPT-2 as in the first exercise, so that an edge has the same value as there."""

    name = "GPT-2"

    def __init__(self) -> None:
        self.reader, self.sender = READER[self.name], SENDER[self.name]
        self.batch = lru_cache(maxsize=None)(gpt2_batch)

    def write(self, sentence: str, items: list[gpt2.Item], head: Head | None = None) -> Tensor:
        return gpt2.head_writes(self.batch(sentence, tuple(items)).trace, head or self.sender)

    def margin(self, sentence: str, items: list[gpt2.Item], change: Tensor) -> Tensor:
        batch = self.batch(sentence, tuple(items))
        return batch.edited(gpt2.Edits(query_input=(self.reader, change)))


def gpt2_batch(sentence: str, items: tuple[gpt2.Item, ...]) -> gpt2.Batch:
    return gpt2.Batch(list(items), sentence)


class DecoderEdge:
    """The same for a model that we open with `decoders`. Every text gets a start token."""

    def __init__(self, name: str) -> None:
        self.name, self.model = name, decoders.load(name)
        self.reader, self.sender = READER[name], SENDER[name]
        self.texts = lru_cache(maxsize=None)(self.run)

    def run(self, sentence: str, items: tuple[gpt2.Item, ...]) -> w21b.Texts:
        return w21b.Texts(self.model, [item.text(sentence) for item in items])

    def write(self, sentence: str, items: list[gpt2.Item], head: Head | None = None) -> Tensor:
        block, index = head or self.sender
        found = self.texts(sentence, tuple(items)).heads[block][:, index]
        size = found.shape[-1]
        module: Any = self.model.blocks[block]
        joined = module.attn.c_proj if self.name == "GPT-2" else module.self_attn.o_proj
        matrix = joined.weight if self.name == "GPT-2" else joined.weight.T
        return found @ matrix[size * index : size * (index + 1)]

    def margin(self, sentence: str, items: list[gpt2.Item], change: Tensor) -> Tensor:
        """`change` has one row per item. It may also hold several changes for all items in a row."""
        texts = self.texts(sentence, tuple(items))
        block, head = self.reader
        resid = with_query(texts, block, head, change)
        for index in range(block + 1, self.model.layers):
            resid = texts.step(index, resid)
        logits, rows = self.model.lens(resid[:, 0]), torch.arange(len(resid))
        right, wrong = (
            [self.model.token(f" {getattr(item, name)}") for item in items]
            * (len(resid) // len(items))
            for name in ("answer", "repeated")
        )
        return logits[rows, right] - logits[rows, wrong]


def with_query(texts: w21b.Texts, block: int, head: int, change: Tensor) -> Tensor:
    """Run one block on the last words, with `change` added to what one head's query reads."""
    model, times = texts.model, len(change) // texts.count
    resid = texts.before[block].repeat(times, 1, 1)
    place = torch.tensor([texts.length - 1])
    query, key, value = w21b.project(model, block, resid, place)
    changed, *_ = w21b.project(model, block, resid + change[:, None].to(resid), place)
    query = query.clone()
    query[:, head] = changed[:, head]
    keys, values = (
        torch.cat([kept.repeat(times, 1, 1, 1), own], dim=2)
        for kept, own in zip(texts.earlier[block], (key, value), strict=True)
    )
    return w21b.finish(model, block, resid, F.scaled_dot_product_attention(query, keys, values))


def open_edge(name: str) -> GPT2Edge | DecoderEdge:
    return GPT2Edge() if name == "GPT-2" else DecoderEdge(name)


# The experiment


def check_format(answer: object, sentences: Sequence[str], count: int) -> None:
    """The notebook runs the experiment first, so it needs the same messages as the check."""
    wanted = {(one, other) for one in sentences for other in sentences}
    assert isinstance(answer, dict) and set(answer) == wanted, (
        f"Return a dictionary with one key for each pair (sending, receiving), {len(wanted)} here."
    )
    assert all(isinstance(one, Tensor) and one.shape == (count,) for one in answer.values()), (
        "Each value should hold one shift per prompt."
    )


def in_both_orders(before: Tensor, only_one: Tensor, only_other: Tensor, after: Tensor) -> dict:
    """What the first of two steps costs, taken first, taken last, and on average."""
    first, last = only_one - before, after - only_other
    return {
        "first": first.mean().item(),
        "last": last.mean().item(),
        "average": w21b.mean_and_interval((first + last) / 2),
    }


def split_the_loss(shifts: dict[tuple[str, str], Tensor]) -> dict:
    """The edge is weaker in the new sentence. How much of that comes with each of its two ends?
    Swap one end first and the other one last. The order matters, so we also take the average."""
    paper, new = shifts["paper", "paper"], shifts["new", "new"]
    only_sender, only_receiver = shifts["new", "paper"], shifts["paper", "new"]
    return {
        "both": (new - paper).mean().item(),
        "sender": in_both_orders(paper, only_sender, only_receiver, new),
        "receiving sentence": in_both_orders(paper, only_receiver, only_sender, new),
    }


def one_model(name: str, cross_edge: Cross, count: int) -> dict:
    """The four cells, and whether the sender's change lost volume (its length) or content (its
    direction)."""
    edge = open_edge(name)
    items = gpt2.deal(64, 64, 64, 64, seed=24)[0][:count]  # the prompts of the first exercise

    def write(sentence: str, items: list[gpt2.Item]) -> Tensor:
        return edge.write(SENTENCES[sentence], items)

    def margin(sentence: str, items: list[gpt2.Item], change: Tensor) -> Tensor:
        return edge.margin(SENTENCES[sentence], items, change)

    shifts = cross_edge(items, list(SENTENCES), write, margin)
    check_format(shifts, list(SENTENCES), count)
    donors = [gpt2.repeat_other_name(item) for item in items]
    change = {sentence: write(sentence, donors) - write(sentence, items) for sentence in SENTENCES}
    size = {sentence: one.norm(dim=-1, keepdim=True) for sentence, one in change.items()}
    at_other_volume = {  # the content of one sentence with the length of the other
        content: change[content] * size[other] / size[content]
        for content, other in (("paper", "new"), ("new", "paper"))
    }
    rescaled = {
        content: {
            sentence: margin(sentence, items, one) - margin(sentence, items, 0 * one)
            for sentence in SENTENCES
        }
        for content, one in at_other_volume.items()
    }
    # The sender's part of the loss, with both changes received in the paper's sentence.
    paper, new = shifts["paper", "paper"], shifts["new", "paper"]
    quieter, louder = rescaled["paper"]["paper"], rescaled["new"]["paper"]
    return {
        "prompts": count,
        "sender": ".".join(map(str, edge.sender)),
        "reader": ".".join(map(str, edge.reader)),
        "example": {sentence: items[1].text(text) for sentence, text in SENTENCES.items()},
        "from": {
            sending: {
                receiving: w21b.mean_and_interval(shifts[sending, receiving])
                for receiving in SENTENCES
            }
            for sending in SENTENCES
        },
        "loss": split_the_loss(shifts),
        "sender's loss": {
            "volume": in_both_orders(paper, quieter, louder, new),
            "content": in_both_orders(paper, louder, quieter, new),
        },
        **{
            f"from {content}, {how}": {
                sentence: w21b.mean_and_interval(one) for sentence, one in rescaled[content].items()
            }
            for content, how in (("new", "as loud as paper"), ("paper", "as quiet as new"))
        },
        "size of the change": {sentence: one.mean().item() for sentence, one in size.items()},
        "donor and prompt from different sentences": mixed_up(edge, items),
    }


def mixed_up(edge: GPT2Edge | DecoderEdge, items: list[gpt2.Item]) -> dict:
    """A tempting mistake: the donor's write in one sentence minus the prompt's in the other."""
    donors = [gpt2.repeat_other_name(item) for item in items]
    shifts = {}
    for sending, receiving in (("paper", "new"), ("new", "paper")):
        here = SENTENCES[receiving]
        change = edge.write(SENTENCES[sending], donors) - edge.write(here, items)
        shift = edge.margin(here, items, change) - edge.margin(here, items, 0 * change)
        shifts[f"{sending} to {receiving}"] = w21b.mean_and_interval(shift)
    return shifts


@torch.no_grad()
def experiment(
    cross_edge: Cross = cross_edge,
    models: Sequence[str] = ("GPT-2", "SmolLM2"),
    count: int = COUNT,
) -> dict:
    """Send an edge's change from one sentence into another."""
    result = {name: one_model(name, cross_edge, count) for name in models}
    if "GPT-2" in result:
        # 1.4.1 puts the start token before every prompt, and so does `DecoderEdge`.
        items = gpt2.deal(64, 64, 64, 64, seed=24)[0][:count]
        result["GPT-2"]["with a start token"] = edge_in(DecoderEdge("GPT-2"), gpt2.PAPER, items)
    return result


# Your own sentence


@torch.no_grad()
def edge_in(edge: GPT2Edge | DecoderEdge, sentence: str, items: list[gpt2.Item]) -> dict:
    """The edge with both ends in one sentence, and how often the model prefers the right name."""
    shift = cross_edge(items, [sentence], edge.write, edge.margin)[sentence, sentence]
    donors = [gpt2.repeat_other_name(item) for item in items]
    change = edge.write(sentence, donors) - edge.write(sentence, items)
    before = edge.margin(sentence, items, 0 * change)
    return {
        **w21b.mean_and_interval(shift),
        "size of the change": change.norm(dim=-1).mean().item(),
        "right": int((before > 0).sum()),
        "prompts": len(items),
    }


def try_sentence(sentence: str, model: str = "GPT-2", count: int = 32) -> None:
    """How strong is the edge in your own sentence? Use {first}, {second}, {repeat}, {place} and
    {thing}, without a space before the three names."""
    edge = open_edge(model)
    items = gpt2.deal(64, 64, 64, 64, seed=24)[1][:count]
    found = edge_in(edge, sentence, items)
    sender, reader = (".".join(map(str, head)) for head in (edge.sender, edge.reader))
    print(
        f"{items[1].text(sentence)} ...\n"
        f"  {model} prefers the right name in {found['right']} of {count} prompts\n"
        f"  the edge from {sender} to {reader}: {w21b.shown(found)}"
    )


# What we print and draw


def steps_table(rows: dict[str, dict]) -> list[str]:
    """What each step costs when it comes first, when it comes last, and on average."""
    return [
        f"  {'':<20}{'first':>7}{'last':>7}{'average':>9}",
        *(
            f"  {name:<20}{row['first']:>7.2f}{row['last']:>7.2f}{row['average']['mean']:>9.2f} "
            "[{:.2f}, {:.2f}]".format(*row["average"]["interval"])
            for name, row in rows.items()
        ),
    ]


def summary(result: dict) -> str:
    """Every number that the guide quotes, after one prompt in both sentences."""
    first = next(iter(result.values()))
    lines = [f"  {name:<8}{text} ..." for name, text in first["example"].items()] + [""]
    for name, row in result.items():
        sizes = row["size of the change"]
        lines += [
            (
                f"{name}, the edge from {row['sender']} to {row['reader']} "
                f"({row['prompts']} prompts). Shift of the margin (logits):"
            ),
            f"  {'the change comes from':<30}"
            + "".join(f"{f'received in {one}':>24}" for one in SENTENCES)
            + f"{'size of the change':>22}",
        ]
        rows = {
            **row["from"],
            "new, as loud as paper": row["from new, as loud as paper"],
            "paper, as quiet as new": row["from paper, as quiet as new"],
        }
        for sending, cells in rows.items():
            size = sizes[sending if sending in sizes else sending.split()[-1]]
            lines.append(
                f"  {sending:<30}"
                + "".join(f"{w21b.shown(cells[one]):>24}" for one in SENTENCES)
                + f"{size:>22.1f}"
            )
        loss = row["loss"]
        lines += [
            "",
            f"  From paper to new, the edge loses {loss['both']:.2f}. If we swap one end at a time:",
            *steps_table({end: loss[end] for end in ("sender", "receiving sentence")}),
            "",
            "  The sender's change, received in paper, if we swap its volume or its content first:",
            *steps_table(row["sender's loss"]),
        ]
        if "with a start token" in row:
            start = w21b.shown(row["with a start token"])
            lines += ["", f"  With a start token, the edge in the paper's sentence is {start}."]
        lines.append("")
    return "\n".join(lines).rstrip()


def draw(result: dict) -> Figure:
    """Two groups of bars per model: the receiving sentence. The color is the sending one."""
    figure, axes = plt.subplots(
        1, len(result), figsize=(8.6, 3.3), sharey=True, layout="constrained", squeeze=False
    )
    colors = {"paper": core.BLUE, "new": core.ORANGE}
    for axis, (name, row) in zip(axes[0], result.items(), strict=True):
        for y, receiving in enumerate(SENTENCES):
            for offset, sending in zip((-0.2, 0.2), SENTENCES, strict=True):
                found = row["from"][sending][receiving]
                low, high = found["interval"]
                axis.barh(
                    y + offset,
                    found["mean"],
                    height=0.36,
                    color=colors[sending],
                    label=None if y else f"change from {TITLES[sending]}",
                )
                axis.plot([low, high], [y + offset] * 2, color=core.INK, linewidth=1.3)
                axis.annotate(
                    w21b.signed(found["mean"]).replace("-", "\N{MINUS SIGN}"),
                    (max(high, 0), y + offset),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9.5,
                    color=core.INK,
                )
        axis.axvline(0, color=core.INK, linewidth=1)
        low, high = axis.get_xlim()
        axis.set_xlim(low, max(high, 0) + 0.2 * (high - low))
        axis.set_yticks(range(len(SENTENCES)), [f"Received in\n{TITLES[one]}" for one in SENTENCES])
        axis.set_ylim(len(SENTENCES) - 0.5, -0.5)
        axis.set_title(
            f"{name}, from {row['sender']} to {row['reader']}",
            loc="left",
            fontsize=11,
            color=core.INK,
        )
        axis.set_xlabel("Shift of the margin (logits)", color=core.MUTED, fontsize=10)
        axis.xaxis.set_major_locator(plt.MaxNLocator(5))
        core.style(axis)
        axis.tick_params(axis="y", labelcolor=core.INK)
    figure.legend(
        *axes[0][0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
        fontsize=9.5,
        labelcolor=core.INK,
    )
    return core.titled(figure, "One edge, with its two ends in different sentences")


# The check


def check(function: Cross) -> None:
    # The number of prompts, the width and the sentences change, so no size can be written out.
    check_with(function, ["one", "two"], count=3, width=5)
    check_with(function, ["red", "green", "blue"], count=5, width=8)


def check_with(function: Cross, sentences: list[str], count: int, width: int) -> None:
    generator = torch.Generator().manual_seed(count)
    pairs = ("Mary", "John"), ("Tom", "Kate"), ("Anna", "Paul"), ("Laura", "Dan"), ("James", "Lisa")
    items = [
        gpt2.Item(names, slot, "barn", "vase")
        for names, slot in zip(pairs[:count], (0, 1, 0, 1, 1), strict=False)
    ]
    donors = [gpt2.repeat_other_name(item) for item in items]
    known = {
        **{item: k for k, item in enumerate(items)},
        **{donor: count + k for k, donor in enumerate(donors)},
    }
    writes = {one: torch.randn(2 * count, width, generator=generator) for one in sentences}
    slopes = {one: torch.randn(2 * count, width, generator=generator) for one in sentences}
    start = {one: 2 + torch.randn(2 * count, generator=generator) for one in sentences}

    def rows(name: str, sentence: str, given: Sequence[gpt2.Item]) -> list[int]:
        assert sentence in sentences, f"The first argument of `{name}` is one of {sentences}."
        unknown = [item for item in given if item not in known]
        assert not unknown, (
            f"`{name}` got a text that is neither a prompt nor its donor: {unknown[0]}. "
            "`gpt2.repeat_other_name` makes the donor of an item."
        )
        return [known[item] for item in given]

    def write(sentence: str, given: Sequence[gpt2.Item]) -> Tensor:
        return writes[sentence][rows("write", sentence, given)].clone()

    def margin(sentence: str, given: Sequence[gpt2.Item], change: Tensor) -> Tensor:
        at = rows("margin", sentence, given)
        assert max(at) < count, (
            "The reader gets the change in the unedited prompt, not in the donor."
        )
        moved = (change * slopes[sentence][at]).sum(-1)
        return start[sentence][at] + moved - 0.1 * moved**2

    def shift(receiving: str, change: Tensor) -> Tensor:
        return margin(receiving, items, change) - start[receiving][:count]

    answer = function(items, sentences, write, margin)
    check_format(answer, sentences, count)
    change = {one: write(one, donors) - write(one, items) for one in sentences}
    for (sending, receiving), found in answer.items():

        def same(other: Tensor, found: Tensor = found) -> bool:
            return torch.allclose(found.double(), other.double(), atol=1e-4)

        right = shift(receiving, change[sending])
        assert not same(right + start[receiving][:count]), (
            "You returned margins. Subtract the margin of the unedited prompt to get a shift."
        )
        assert not same(shift(receiving, -change[sending])), (
            "Your change points the wrong way. It should turn the prompt's output into the donor's."
        )
        if sending != receiving:
            assert not same(shift(sending, change[receiving])), (
                "You mixed up the two ends. The key is (sending, receiving), in this order."
            )
            mixed = write(sending, donors) - write(receiving, items)
            assert not same(shift(receiving, mixed)), (
                "Your change is the donor in one sentence minus the prompt in the other. It also "
                "holds everything else that differs between the two sentences."
            )
            assert not same(shift(receiving, change[receiving])), (
                f"For the key {(sending, receiving)}, the change should come from {sending!r}."
            )
        assert same(right), (
            f"Not yet, for the key {(sending, receiving)}: take the donor's write minus the "
            "prompt's write, both in the sending sentence, and give it to the reader in the "
            "receiving sentence."
        )


BROKEN = '''
def broken_cross_edge(items, sentences, write, margin):
    donors = [gpt2.repeat_other_name(item) for item in items]
    shifts = {}
    for sending in sentences:
        for receiving in sentences:
            # The donor's write replaces the write that the reader would have got.
            change = write(sending, donors) - write(receiving, items)
            before = margin(receiving, items, torch.zeros_like(change))
            shifts[sending, receiving] = margin(receiving, items, change) - before
    return shifts
'''
BROKEN_RUN = "w24b.experiment(cross_edge=broken_cross_edge)"


if __name__ == "__main__":
    core.command("W24b", experiment, summary, draw)
