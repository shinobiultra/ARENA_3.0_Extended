"""W03: what happens if one block of GPT-2 forgets the causal mask?

We change what the words may read in one block at a time, and leave the other eleven as they are.
Then we measure how well GPT-2 predicts the next word.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor
from torch.testing import assert_close

from . import gpt2_core as core

LENGTH = 128  # words in a text, after the beginning-of-text token
STEP = 4  # we score every fourth word
OTHER_LENGTHS = {32: (20, 1), 400: (6, 12)}  # words in a text: how many texts, and the step
OWN, NONE, BUT_NEXT = "GPT-2's mask", "no mask", "all but the next word"
INDUCTION = {5: [1, 5], 6: [9], 7: [2, 10]}  # block: heads, the five that lesson 1.2 finds
SENTENCE = "My neighbor keeps her red bicycle in the kitchen because the garage is full of bees."

Attend = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]


def attend(query: Tensor, key: Tensor, value: Tensor, may_read: Tensor) -> Tensor:
    """Let every word read the words that `may_read` allows, and mix their values.
    Return one mixed value per word, `[text, head, word, 64]`.

    `query`, `key` and `value` are [text, head, word, 64]. `may_read` is [word, word]. Its entry
    in row i and column j is True if word i may read word j.
    """
    scores = query @ key.transpose(-1, -2) / query.shape[-1] ** 0.5
    weights = scores.masked_fill(~may_read, -torch.inf).softmax(dim=-1)
    return weights @ value


# Texts, and what the words may read


def course_pages(count: int, length: int) -> Tensor:
    """Pieces of the first four ARENA pages, taken at equal distances, code included."""
    tokenizer, _ = core.load()
    folder = core.HERE.parents[2] / "chapter0_fundamentals" / "instructions" / "pages"
    pages = sorted(folder.glob("*.md"))[:4]
    text = "\n".join(page.read_text(encoding="utf-8") for page in pages)
    tokens = torch.tensor(tokenizer(text, verbose=False).input_ids)
    starts = torch.linspace(0, len(tokens) - length, count).long()
    first = torch.full((count, 1), tokenizer.bos_token_id)
    return torch.cat([first, tokens[starts[:, None] + torch.arange(length)]], dim=1)


def rules(size: int) -> dict[str, Tensor]:
    """Three versions of `may_read`. Rows ask, columns are read."""
    place = torch.arange(size)
    ahead = place - place[:, None]  # how many words later the column stands
    return {OWN: ahead <= 0, NONE: ahead < size, BUT_NEXT: ahead != 1}


# GPT-2, one block at a time


def queries_keys_values(index: int, resid: Tensor) -> list[Tensor]:
    block = core.load()[1].transformer.h[index]
    parts = block.attn.c_attn(block.ln_1(resid)).split(core.WIDTH, dim=-1)
    return [part.unflatten(-1, (core.HEADS, -1)).transpose(1, 2) for part in parts]


def finish_block(index: int, resid: Tensor, mixed: Tensor) -> Tensor:
    """Everything a block does after its words have read each other."""
    block = core.load()[1].transformer.h[index]
    resid = resid + block.attn.c_proj(mixed.transpose(1, 2).flatten(2))
    return resid + block.mlp(block.ln_2(resid))


def stock_block(index: int, resid: Tensor) -> Tensor:
    mask = rules(resid.shape[1])[OWN]
    return finish_block(index, resid, attend(*queries_keys_values(index, resid), mask))


class Text:
    """Some texts, GPT-2's states for them, and its loss at the places we score."""

    def __init__(self, tokens: Tensor, step: int) -> None:
        self.tokens = tokens
        self.places = torch.arange(1, tokens.shape[1] - 1, step)  # each has a next word
        self.next = tokens[:, self.places + 1]
        self.other = self.next.roll(1, 0)  # what the text before this one has there
        self.states = [core.embed(tokens)]
        for index in range(core.LAYERS):
            self.states.append(stock_block(index, self.states[-1]))
        self.stock = self.score(self.states[-1])

    def score(self, final: Tensor) -> dict[str, Tensor]:
        """The loss for the next word, the loss for the other text's word, and the hits."""
        logits = core.lens(final[:, self.places])
        total = logits.logsumexp(-1)
        found = {"right": (logits.argmax(-1) == self.next).float().mean(1)}
        for name, words in (("loss", self.next), ("other loss", self.other)):
            found[name] = (total - logits.gather(-1, words[..., None])[..., 0]).mean(1)
        return found

    def change(self, index: int, mixed: Tensor, kind: str = "loss") -> dict:
        """Put `mixed` into one block, run the later blocks as usual, and compare the loss."""
        resid = finish_block(index, self.states[index], mixed)
        if torch.equal(resid, self.states[index + 1]):  # then nothing after it changes either
            found = self.stock
        else:
            for later in range(index + 1, core.LAYERS):
                resid = stock_block(later, resid)
            found = self.score(resid)
        change = found[kind] - self.stock[kind]
        return {
            "change": change.mean().item(),
            "interval": core.interval(change),
            "right": found["right"].mean().item(),
            "texts that gain": int((change < 0).sum()),
        }


# The experiment


def every_block(text: Text, attend: Attend) -> dict:
    """The main result: change what one block may read, for each block and each rule."""
    rows = {rule: [] for rule in rules(1)}
    for index in range(core.LAYERS):
        parts = queries_keys_values(index, text.states[index])
        for rule, may_read in rules(text.tokens.shape[1]).items():
            rows[rule].append(text.change(index, attend(*parts, may_read)))
    return rows


def weights_without_mask(text: Text, index: int, attend: Attend) -> Tensor:
    """The attention itself, [text, head, word, word]. Mixing rows of the identity returns it."""
    query, key, _ = queries_keys_values(index, text.states[index])
    size = query.shape[2]
    identity = torch.eye(size).expand(*query.shape[:2], size, size)
    return attend(query, key, identity, rules(size)[NONE])


def next_word_attention(text: Text, attend: Attend) -> dict:
    """How much each head looks at the next word once its block has no mask."""
    on_next = torch.stack(
        [
            weights_without_mask(text, index, attend).diagonal(1, -2, -1)[..., 1:].mean((0, 2))
            for index in range(core.LAYERS)
        ]
    )
    order = on_next.flatten().argsort(descending=True).tolist()
    return {
        f"{block}.{head}": {
            "attention": on_next[block, head].item(),
            "place": order.index(block * core.HEADS + head) + 1,
        }
        for block, heads in INDUCTION.items()
        for head in heads
    }


def what_they_copy(text: Text, attend: Attend) -> dict:
    """Two more versions of blocks 5, 6 and 7 without a mask."""
    found = {}
    masks = rules(text.tokens.shape[1])
    for index, heads in INDUCTION.items():
        query, key, value = queries_keys_values(index, text.states[index])
        only_these = attend(query, key, value, masks[OWN]).clone()
        only_these[:, heads] = attend(query, key, value, masks[NONE])[:, heads]
        # Every word looks where it wants. If it looks at the next word, it finds the word that
        # stands there in another text.
        on_next = weights_without_mask(text, index, attend).diagonal(1, -2, -1)[..., None]
        swapped = attend(query, key, value, masks[NONE]).clone()
        swapped[:, :, :-1] += on_next * (value.roll(1, 0) - value)[:, :, 1:]
        found[str(index)] = {
            "induction heads only": text.change(index, only_these),
            "another word there": text.change(index, swapped),
            "another word there, loss for that word": text.change(index, swapped, "other loss"),
        }
    return found


def far_words(text: Text, attend: Attend) -> dict:
    """Block 0 without a mask: how much attention leaves, and is it the leaving that hurts?"""
    weights = weights_without_mask(text, 0, attend)
    _, _, value = queries_keys_values(0, text.states[0])
    return {
        "attention on later words": weights.triu(1)[:, :, 1:-1].sum(-1).mean().item(),
        "reads nothing there": text.change(0, weights.tril() @ value),
    }


def other_lengths(attend: Attend) -> dict:
    found = {}
    for length, (count, step) in OTHER_LENGTHS.items():
        text = Text(course_pages(count, length), step)
        no_mask = rules(length + 1)[NONE]
        found[str(length)] = {"texts": count} | {
            str(index): text.change(
                index, attend(*queries_keys_values(index, text.states[index]), no_mask)
            )
            for index in (0, 7)
        }
    return found


def example(attend: Attend, index: int = 7) -> list[dict]:
    """One sentence. Where does the true next word stand in GPT-2's list, and what stands first?"""
    tokenizer, _ = core.load()
    text = Text(core.encode([SENTENCE]), 1)
    parts = queries_keys_values(index, text.states[index])
    resid = finish_block(
        index, text.states[index], attend(*parts, rules(len(text.tokens[0]))[NONE])
    )
    for later in range(index + 1, core.LAYERS):
        resid = stock_block(later, resid)
    rows = []
    for row, place in enumerate(text.places.tolist()):
        true = text.next[0, row]
        shown = {"word": tokenizer.decode(text.tokens[0, place]), "next": tokenizer.decode(true)}
        for name, final in (("GPT-2", text.states[-1]), ("no mask", resid)):
            logits = core.lens(final[0, place])
            shown[f"{name} says"] = tokenizer.decode(logits.argmax())
            shown[f"{name}, place of next"] = int((logits > logits[true]).sum()) + 1
        rows.append({name: str(value).strip() for name, value in shown.items()})
    return rows


@torch.no_grad()
def experiment(attend: Attend = attend, count: int = 12) -> dict:
    """Change what the words may read in one block, and measure the loss for the next word."""
    text = Text(course_pages(count, LENGTH), STEP)
    return {
        "texts": count,
        "words in a text": LENGTH,
        "scored words in a text": len(text.places),
        "GPT-2": {name: text.stock[name].mean().item() for name in ("loss", "right")},
        "blocks": every_block(text, attend),
        "next word": next_word_attention(text, attend),
        "blocks 5 to 7": what_they_copy(text, attend),
        "block 0": far_words(text, attend),
        "other lengths": other_lengths(attend),
        "example": example(attend),
    }


# What we print and draw


def signed(value: float) -> str:
    shown = f"{value:+.2f}"
    return "0.00" if float(shown) == 0 else shown


def show(row: dict) -> str:
    low, high = map(signed, row["interval"])
    return f"{signed(row['change'])} [{low}, {high}]"


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def summary(result: dict) -> str:
    """Every number that the guide quotes, then one sentence with GPT-2's guesses."""
    stock, blocks = result["GPT-2"], result["blocks"]
    lines = [
        (
            f"GPT-2 as it is: loss {stock['loss']:.2f}, next word right {percent(stock['right'])} "
            f"({result['texts']} texts, {result['scored words in a text']} words scored in each)"
        ),
        "",
        "change in loss, below zero is better, 95% intervals over texts",
        "block" + "".join(f"{rule:>24}" for rule in blocks) + f"{'right, no mask':>17}",
    ]
    for index in range(core.LAYERS):
        cells = "".join(f"{show(rows[index]):>24}" for rows in blocks.values())
        lines.append(f"{index:>5}{cells}{percent(blocks[NONE][index]['right']):>17}")

    lines += ["", "without a mask, attention on the next word (place among all 144 heads)"]
    lines.append(
        "  "
        + "   ".join(
            f"{head}: {percent(row['attention'])} ({row['place']})"
            for head, row in result["next word"].items()
        )
    )

    lines += [
        "",
        f"{'more changes in loss':<43}" + "".join(f"{f'block {i}':>22}" for i in INDUCTION),
    ]
    copied = result["blocks 5 to 7"]
    for name in next(iter(copied.values())):
        cells = "".join(f"{show(row[name]):>22}" for row in copied.values())
        lines.append(f"  {name:<41}{cells}")

    far = result["block 0"]
    lines += [
        "",
        f"block 0 without a mask puts {percent(far['attention on later words'])} on later words",
        f"  reads them:                    {show(blocks[NONE][0])}",
        f"  looks there but reads nothing: {show(far['reads nothing there'])}",
        "",
        "no mask, other text lengths",
    ]
    for length, row in result["other lengths"].items():
        lines.append(
            f"  {length:>3} words, {row['texts']:>2} texts:  "
            f"block 0 {show(row['0'])}   block 7 {show(row['7'])}"
        )

    shown = result["example"]
    wide = [
        max(len(row[name]) for row in [dict(zip(shown[0], shown[0])), *shown]) for name in shown[0]
    ]
    lines += ["", "one sentence: block 7 with its mask and without"]
    for row in (list(shown[0]), *(list(row.values()) for row in shown)):
        cells = (f"{cell:<{size + 2}}" for cell, size in zip(row, wide, strict=True))
        lines.append("  " + "".join(cells).rstrip())
    return "\n".join(lines)


def apart(heights: list[float], gap: float) -> list[float]:
    """Move labels up or down until they are at least `gap` apart."""
    placed = list(heights)
    order = sorted(range(len(placed)), key=placed.__getitem__)
    for _ in range(200):
        for low, high in pairwise(order):
            missing = gap - (placed[high] - placed[low])
            if missing > 0:
                placed[low] -= missing / 2
                placed[high] += missing / 2
    return placed


def draw(result: dict) -> Figure:
    """The change in loss for each block and each rule."""
    looks = {
        OWN: ("D", 4.5, core.INK, "white", 0),
        BUT_NEXT: ("o", 7, core.BLUE, "white", 0.13),
        NONE: ("o", 9, core.ORANGE, core.ORANGE, -0.13),
    }
    blocks = result["blocks"]
    every = [edge for rows in blocks.values() for row in rows for edge in row["interval"]]
    low, high = min(-1, *every), max(1, *every)
    margin = 0.08 * (high - low)
    figure, axis = plt.subplots(figsize=(8.6, 5), layout="constrained")
    axis.plot([-0.6, 11.3], [0, 0], color=core.INK, linewidth=1)
    for rule, (marker, size, color, face, shift) in looks.items():
        for index, row in enumerate(blocks[rule]):
            place = index + shift
            axis.plot([place, place], row["interval"], color=color, linewidth=1.6, alpha=0.6)
            axis.plot(
                place, row["change"], marker, markersize=size, color=color, markerfacecolor=face
            )
    heights = apart([blocks[rule][-1]["change"] for rule in looks], 0.07 * (high - low))
    for (rule, look), height in zip(looks.items(), heights, strict=True):
        axis.text(
            11.45,
            height,
            rule,
            color=look[2],
            fontweight="bold",
            va="center",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
    for height, words, side in ((high, "worse than GPT-2", "top"), (low, "better", "bottom")):
        axis.text(14.3, height, words, color=core.MUTED, va=side, ha="right", style="italic")
    axis.set_xlim(-0.6, 14.4)
    axis.set_ylim(low - margin, high + margin)
    axis.set_xticks(range(core.LAYERS))
    axis.set_xlabel("The one block we changed", color=core.MUTED, x=0.41)
    axis.set_ylabel("Change in loss for the next word (nats)", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "Change what the words may read in one block")


# The check


def check(function: Attend) -> None:
    for sizes in ((2, 3, 5, 6), (1, 2, 7, 10)):
        check_with(function, *sizes)


def check_with(function: Attend, texts: int, heads: int, words: int, width: int) -> None:
    generator = torch.Generator().manual_seed(words)
    query, key, value = torch.randn(3, texts, heads, words, width, generator=generator) * 1.5
    # Any rule may come in, not only the causal one. Here every word may read itself and more.
    may_read = torch.rand(words, words, generator=generator) < 0.5
    may_read |= torch.eye(words, dtype=torch.bool)
    inputs = {"query": query, "key": key, "value": value, "may_read": may_read}
    kept = {name: tensor.clone() for name, tensor in inputs.items()}
    answer = function(*inputs.values())
    for name, tensor in inputs.items():
        assert torch.equal(tensor, kept[name]), f"Your function changed `{name}` itself."
    assert isinstance(answer, Tensor), "Return one tensor, the mixed values."
    assert answer.shape == value.shape, (
        f"Return one mixed value per word, {list(value.shape)}. Yours is {list(answer.shape)}."
    )
    answer = answer.to(value)
    assert answer.isfinite().all(), (
        "Some of your numbers are not finite. Take the softmax over the words that are read, "
        "which is the last dimension of the scores."
    )

    products = query @ key.transpose(-1, -2)
    scores = products / width**0.5

    def mix(scores: Tensor, may_read: Tensor, hidden: float = -torch.inf, dim: int = -1) -> Tensor:
        return scores.masked_fill(~may_read, hidden).softmax(dim) @ value

    causal = torch.ones_like(may_read).tril()
    mistakes = [
        (
            mix(scores, may_read.T),
            "Rows of `may_read` ask and columns are read. You have it the other way around.",
        ),
        (
            mix(scores.transpose(-1, -2), may_read),
            "Rows of the scores should ask and columns should be read. Use query @ key.",
        ),
        (
            (scores.softmax(-1) * may_read) @ value,
            "Hide words before the softmax, not after it. A word's weights should add up to 1.",
        ),
        (
            mix(scores, may_read, hidden=0.0),
            "A score of 0 still gets some attention. Set hidden scores to minus infinity.",
        ),
        (mix(products, may_read), "Divide the scores by the square root of the head's width."),
        (
            mix(products / width, may_read),
            "Divide the scores by the square root of the head's width, not by the width.",
        ),
        (
            mix(scores, may_read, dim=-2),
            "Take the softmax over the words that are read, the last dimension of the scores.",
        ),
        (scores.softmax(-1) @ value, "Your function doesn't use `may_read`."),
        (mix(scores, causal), "Use the `may_read` you are given, not a causal mask of your own."),
        (mix(scores, ~may_read | torch.eye(words, dtype=torch.bool)), "True means may read."),
    ]
    for wrong, message in mistakes:
        assert not torch.allclose(answer, wrong, atol=1e-4, rtol=1e-4), message
    right = F.scaled_dot_product_attention(query, key, value, attn_mask=may_read)
    assert_close(
        answer,
        right,
        atol=1e-4,
        rtol=1e-4,
        msg="Not yet. Score every pair, divide, hide what a word may not read, take the softmax, "
        "and mix the values with those weights.",
    )


BROKEN = '''
def broken_attend(query, key, value, may_read):
    scores = query @ key.transpose(-1, -2) / query.shape[-1] ** 0.5
    may_read = may_read.transpose(-1, -2)  # rows and columns swapped
    weights = scores.masked_fill(~may_read, -torch.inf).softmax(dim=-1)
    return weights @ value
'''
BROKEN_RUN = "w03.experiment(attend=broken_attend, count=6)"


if __name__ == "__main__":
    core.command("W03", experiment, summary, draw)
