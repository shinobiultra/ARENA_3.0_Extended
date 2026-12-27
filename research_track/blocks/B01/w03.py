"""W03: what happens if one block of GPT-2 forgets the causal mask?

We change what the words may read in one block at a time, and leave the other eleven as they are.
Then we measure how well GPT-2 predicts the next word.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core

LENGTH = 128  # words in a text, after the beginning-of-text token
STEP = 4  # we score every fourth word
RULES = OWN, NONE, BUT_NEXT = "GPT-2's mask", "no mask", "all but the next word"
INDUCTION = {5: [1, 5], 6: [9], 7: [2, 10]}  # block: heads, the five that lesson 1.2 finds
REPEATED = (5, 1), (5, 8), (7, 2), (7, 10), (7, 11)
# More heads of block 7. The first one gains the most on its own, but needs many repeats to start.
BLOCK_7 = {
    "7.11 alone": [11],
    "7.2, 7.10 and 7.11": [2, 10, 11],
    "the nine others": [0, 1, 3, 4, 5, 6, 7, 8, 9],
}
SENTENCE = "My neighbor keeps her red bicycle in the kitchen because the garage is full of bees."

Rules = Callable[[int], Tensor]


def rules(words: int) -> Tensor:
    """Write down three rules for what a word may read: GPT-2's own mask, no mask at all, and no
    mask except that no word may read the word right after it. Return True and False in the shape
    `[3, word, word]`. Entry `[rule, i, j]` is True if word i may read word j.
    """
    place = torch.arange(words)
    ahead = place - place[:, None]  # how many words after i does j stand?
    return torch.stack([ahead <= 0, ahead < words, ahead != 1])


# Texts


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


# GPT-2, one block at a time


def queries_keys_values(index: int, resid: Tensor) -> list[Tensor]:
    block = core.load()[1].transformer.h[index]
    parts = block.attn.c_attn(block.ln_1(resid)).split(core.WIDTH, dim=-1)
    return [part.unflatten(-1, (core.HEADS, -1)).transpose(1, 2) for part in parts]


def weights(query: Tensor, key: Tensor, may_read: Tensor) -> Tensor:
    """How much every word reads of every other word, `[text, head, word, word]`."""
    scores = query @ key.transpose(-1, -2) / query.shape[-1] ** 0.5
    return scores.masked_fill(~may_read, -torch.inf).softmax(dim=-1)


def finish_block(index: int, resid: Tensor, mixed: Tensor) -> Tensor:
    """Everything a block does after its words have read each other."""
    block = core.load()[1].transformer.h[index]
    resid = resid + block.attn.c_proj(mixed.transpose(1, 2).flatten(2))
    return resid + block.mlp(block.ln_2(resid))


def stock_block(index: int, resid: Tensor) -> Tensor:
    query, key, value = queries_keys_values(index, resid)
    causal = torch.ones(resid.shape[1], resid.shape[1], dtype=torch.bool).tril()
    return finish_block(index, resid, weights(query, key, causal) @ value)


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

    def run(self, index: int, mixed: Tensor) -> dict[str, Tensor]:
        """Put `mixed` into one block, run the later blocks as usual, and score the result."""
        resid = finish_block(index, self.states[index], mixed)
        if torch.equal(resid, self.states[index + 1]):  # then nothing after it changes either
            return self.stock
        for later in range(index + 1, core.LAYERS):
            resid = stock_block(later, resid)
        return self.score(resid)

    def compare(self, found: dict[str, Tensor], kind: str = "loss") -> dict:
        change = found[kind] - self.stock[kind]
        return {
            "change": change.mean().item(),
            "interval": core.interval(change),
            "right": found["right"].mean().item(),
            "texts that gain": int((change < 0).sum()),
        }

    def change(self, index: int, mixed: Tensor) -> dict:
        return self.compare(self.run(index, mixed))


# The experiment


@torch.no_grad()
def when_words_repeat(times: int, words: int = 10, lists: int = 24) -> Tensor:
    """Repeat a list of random words. How much attention does each head put on the word that came
    next the times before? With GPT-2's own mask, as `[block, head]`.
    """
    tokenizer, _ = core.load()
    generator = torch.Generator().manual_seed(0)
    random = torch.randint(1000, 40_000, (lists, words), generator=generator)
    first = torch.full((lists, 1), tokenizer.bos_token_id)
    tokens = torch.cat([first, random.repeat(1, times)], dim=1)
    ask = torch.arange(1 + words * (times - 1), tokens.shape[1])  # the words of the last round
    causal = torch.ones(tokens.shape[1], tokens.shape[1], dtype=torch.bool).tril()
    resid, found = core.embed(tokens), []
    for index in range(core.LAYERS):
        query, key, _ = queries_keys_values(index, resid)
        looks = weights(query, key, causal)
        earlier = [looks[:, :, ask, ask + 1 - words * back] for back in range(1, times)]
        found.append(torch.stack(earlier).sum(0).mean((0, 2)))
        resid = stock_block(index, resid)
    return torch.stack(found)


def every_block(text: Text, may_read: Tensor) -> dict:
    """The main result: change what one block may read, for each block and each rule."""
    found = {rule: [] for rule in RULES}
    for index in range(core.LAYERS):
        query, key, value = queries_keys_values(index, text.states[index])
        for rule, allowed in zip(RULES, may_read, strict=True):
            mixed = weights(query, key, allowed) @ value
            found[rule].append(text.change(index, mixed))
    return found


def with_and_without(text: Text, index: int) -> tuple[Tensor, Tensor, Tensor]:
    """One block's attention with GPT-2's mask, its attention without a mask, and its values."""
    query, key, value = queries_keys_values(index, text.states[index])
    everything = torch.ones(query.shape[2], query.shape[2], dtype=torch.bool)
    return weights(query, key, everything.tril()), weights(query, key, everything), value


def next_word_attention(text: Text) -> dict:
    """How much each head looks at the next word once its block has no mask."""
    on_next = torch.stack(
        [
            with_and_without(text, index)[1].diagonal(1, -2, -1)[..., 1:].mean((0, 2))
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


def these(heads: list[int]) -> Tensor:
    """True for the given heads, in a shape that fits `[text, head, word, 64]`."""
    return torch.isin(torch.arange(core.HEADS), torch.tensor(heads))[:, None, None]


def what_they_copy(text: Text) -> dict:
    """Blocks 5, 6 and 7 again: open the mask for some heads, and change what they find."""
    found = {}
    for index, heads in INDUCTION.items():
        with_mask, without, value = with_and_without(text, index)
        masked, opened = with_mask @ value, without @ value
        # The heads look where they want. If they look at the next word, they find the word that
        # stands there in another text.
        swapped = opened.clone()
        swapped[:, :, :-1] += (
            without.diagonal(1, -2, -1)[..., None] * (value.roll(1, 0) - value)[:, :, 1:]
        )
        chosen = these(heads)
        other_word = text.run(index, torch.where(chosen, swapped, masked))
        found[str(index)] = {
            "no mask for the induction heads": text.change(
                index, torch.where(chosen, opened, masked)
            ),
            "no mask for the other heads": text.change(index, torch.where(chosen, masked, opened)),
            "induction heads find another word": text.compare(other_word),
            "the same, loss for that word": text.compare(other_word, "other loss"),
        }
    return found


def more_of_block_7(text: Text) -> dict:
    """Open the mask in block 7 for other groups of heads."""
    with_mask, without, value = with_and_without(text, 7)
    masked, opened = with_mask @ value, without @ value
    return {
        name: text.change(7, torch.where(these(heads), opened, masked))
        for name, heads in BLOCK_7.items()
    }


def example(index: int = 7) -> list[dict]:
    """One sentence. Where does the true next word stand in GPT-2's list, and what stands first?"""
    tokenizer, _ = core.load()
    text = Text(core.encode([SENTENCE]), 1)
    _, without, value = with_and_without(text, index)
    resid = finish_block(index, text.states[index], without @ value)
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
def experiment(rules: Rules = rules, count: int = 12) -> dict:
    """Change what the words may read in one block, and measure the loss for the next word."""
    text = Text(course_pages(count, LENGTH), STEP)
    return {
        "texts": count,
        "words in a text": LENGTH,
        "scored words in a text": len(text.places),
        "GPT-2": {name: text.stock[name].mean().item() for name in ("loss", "right")},
        "blocks": every_block(text, rules(text.tokens.shape[1]).bool()),
        "next word": next_word_attention(text),
        "blocks 5 to 7": what_they_copy(text),
        "no mask in block 7 for": more_of_block_7(text),
        "attention when words repeat": {
            f"{times} times": {
                f"{block}.{head}": looks[block, head].item() for block, head in REPEATED
            }
            for times, looks in ((times, when_words_repeat(times)) for times in (2, 5))
        },
        "example": example(),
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
    for heads, row in result["no mask in block 7 for"].items():
        lines.append(f"  block 7, no mask for {heads}: {show(row)}")

    lines += ["", "attention on the right word when 10 random words come again and again"]
    for times, row in result["attention when words repeat"].items():
        cells = "   ".join(f"{head}: {percent(share)}" for head, share in row.items())
        lines.append(f"  {times}: {cells}")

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


def check(function: Rules) -> None:
    for words in (6, 9, 129):  # 129 is what the experiment asks for
        check_with(function, words)


def check_with(function: Rules, words: int) -> None:
    answer = function(words)
    assert isinstance(answer, Tensor), (
        "Return one tensor. `torch.stack` puts your three rules together."
    )
    assert answer.shape == (3, words, words), (
        f"Return three rules, {[3, words, words]}. Yours is {list(answer.shape)}."
    )
    assert ((answer == 0) | (answer == 1)).all(), (
        "Return True and False. We turn them into minus infinity later."
    )
    own, none, but_next = answer.bool()
    everything = torch.ones(words, words, dtype=torch.bool)
    causal = everything.tril()
    not_next = causal | everything.triu(2)

    turned = "Rows ask and columns are read. You have it the other way around in the {} rule."
    flipped = "True means may read. You have it the other way around in the {} rule."
    mistakes = [
        (own, causal.T, turned.format("first")),
        (own, ~causal, flipped.format("first")),
        (own, causal.tril(-1), "Under GPT-2's own mask, a word may also read itself."),
        (none, ~everything, flipped.format("second")),
        (but_next, not_next.T, turned.format("third")),
        (but_next, ~not_next, flipped.format("third")),
        (
            but_next,
            not_next & causal,
            "The third rule hides one word from each word, not all later ones.",
        ),
    ]
    for rule, wrong, message in mistakes:
        assert not torch.equal(rule, wrong), message
    assert torch.equal(own, causal), "Not yet. First rule: word i may read the words 0 to i."
    assert torch.equal(none, everything), "Not yet. Second rule: every word may read every word."
    assert torch.equal(but_next, not_next), (
        "Not yet. Third rule: word i may read every word except word i + 1."
    )


BROKEN = '''
def broken_rules(words):
    place = torch.arange(words)
    ahead = place[:, None] - place  # rows and columns swapped
    return torch.stack([ahead <= 0, ahead < words, ahead != 1])
'''
BROKEN_RUN = "w03.experiment(rules=broken_rules, count=6)"


if __name__ == "__main__":
    core.command("W03", experiment, summary, draw)
