"""W01: a reader finds fitting phrases for a state. Does GPT-2 use that state?

GPT-2 reads a sentence with two facts, such as an hour and a color, and then a question about one
of them. We compare the state at the hour with a bank of phrases. Then we swap it for the state of
another hour, and see whether the answer changes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import NamedTuple

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure
from torch import Tensor

from . import gpt2_core as core

HOURS = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
]
COLORS = ["blue", "grey", "red", "black", "white", "pink", "yellow", "green"]
CITIES = ["Paris", "London", "Berlin", "Rome", "Boston", "Chicago", "Moscow", "Tokyo"]
NAMES = ["Anna", "Peter", "Maria", "Tom", "Laura", "David", "Sarah", "James"]
BANK = (
    (HOURS, ("We met at {}", "Dinner is at {}", "The film starts at {}")),
    (COLORS, ("Her dress was {}", "The house is {}", "He painted it {}")),
    (CITIES, ("We flew to {}", "She was born in {}", "The office is in {}")),
    (NAMES, ("I talked to {}", "The letter is from {}", "They waited for {}")),
)
UNRELATED = (
    "a loaf of bread",
    "The dog barked",
    "She plays the piano",
    "a glass of water",
    "He read the book",
    "The river froze",
    "They won the game",
    "a plate of rice",
    "The baby slept",
    "He lost his keys",
    "The train was late",
    "a cup of coffee",
)
BLOCKS = (0, 6, 8, 9, 10, 11)  # we read and swap just before these
SHOWN = 6  # the block whose phrases we print
# 48 pairs of an hour and another word. Every hour comes with four of the eight others.
PAIRS = [(hour, (hour + 2 * step) % 8) for hour in range(12) for step in range(4)]
EXAMPLE = 32  # nine and blue
READER, ASKED, NOT_ASKED = "reader names it", "swap, asked for it", "swap, asked for the other"

Run = Callable[[Tensor], Tensor]
Swap = Callable[[Run, Tensor, int, Tensor], Tensor]


class Frame(NamedTuple):
    """A sentence with an hour and another fact, and a question about each."""

    fact: str
    about_hour: str
    about_other: str
    others: Sequence[str]


FRAMES = {
    "sky": Frame(
        "The clock shows {hour} and the sky looks {other}.",
        " The clock shows",
        " The sky looks",
        COLORS,
    ),
    "sky first": Frame(
        "The sky looks {other} and the clock shows {hour}.",
        " The clock shows",
        " The sky looks",
        COLORS,
    ),
    "city": Frame(
        "The train leaves at {hour} and the driver lives in {other}.",
        " The train leaves at",
        " The driver lives in",
        CITIES,
    ),
    "name": Frame(
        "The shop opens at {hour} and the owner is called {other}.",
        " The shop opens at",
        " The owner is called",
        NAMES,
    ),
}


def answer_changes(
    run: Callable[[Tensor], Tensor], states: Tensor, position: int, donors: Tensor
) -> Tensor:
    """Swap the state of one word in every sentence, and let GPT-2 finish. Return one True or
    False per sentence: is its best next word a different one now?

    `run` takes states like `states`, [sentence, word, 768], through the remaining blocks. It
    returns GPT-2's scores for the next word, [sentence, vocabulary]. `donors` is [sentence, 768].
    """
    edited = states.clone()
    edited[:, position] = donors
    return run(edited).argmax(dim=-1) != run(states).argmax(dim=-1)


# The demo: a reader that lists the most similar phrases


class Bank(NamedTuple):
    phrases: list[str]
    names: list[str]  # the hour, color, city or name in each phrase, or ""
    states: Tensor  # [phrase, blocks run, 768], at the last word of each phrase


def build_bank() -> Bank:
    tokenizer, _ = core.load()
    found = [(one.format(word), word) for words, some in BANK for word in words for one in some]
    found += [(phrase, "") for phrase in UNRELATED]
    phrases, names = map(list, zip(*found, strict=True))
    lengths = torch.tensor([len(tokenizer(phrase).input_ids) for phrase in phrases])
    states = torch.empty(len(phrases), core.LAYERS + 1, core.WIDTH)
    for length in lengths.unique():
        rows = (lengths == length).nonzero()[:, 0]
        states[rows] = core.states(core.encode([phrases[row] for row in rows.tolist()]))[:, :, -1]
    return Bank(phrases, names, states)


def similarity(states: Tensor, bank: Tensor) -> Tensor:
    """The cosine between every state and every phrase, [state, phrase]."""
    return torch.nn.functional.normalize(states, dim=-1) @ (
        torch.nn.functional.normalize(bank, dim=-1).T
    )


# GPT-2, stopped just before one block


class Rest:
    """Runs GPT-2 from one block to the end, on `[sentence, word, 768]`."""

    def __init__(self, block: int, states: Tensor, scores: Tensor) -> None:
        self.block, self.states, self.scores = block, states, scores

    def __call__(self, states: Tensor) -> Tensor:
        if torch.equal(states, self.states):  # nobody touched them, so we know the scores
            return self.scores
        for index in range(self.block, core.LAYERS):
            states, _ = core.run_block(index, states)
        return core.lens(states[:, -1])


def write(
    frame: Frame, pairs: Sequence[tuple[int, int]], hours_on: int = 0, others_on: int = 0
) -> list[str]:
    """The sentences without a question, perhaps with a later hour or another second word."""
    return [
        frame.fact.format(
            hour=HOURS[(hour + hours_on) % 12], other=frame.others[(other + others_on) % 8]
        )
        for hour, other in pairs
    ]


def place_that_differs(tokens: Tensor, twins: Tensor) -> int:
    (place,) = (tokens != twins).any(0).nonzero()[:, 0].tolist()
    return place


# The experiment


def one_frame(frame: Frame, bank: Bank, answer_changes: Swap) -> dict:
    texts = write(frame, PAIRS)
    words = {
        "hour": [HOURS[hour] for hour, _ in PAIRS],
        "other": [frame.others[one] for _, one in PAIRS],
    }
    asked, right = {}, torch.ones(len(PAIRS), dtype=torch.bool)
    for word, question in (("hour", frame.about_hour), ("other", frame.about_other)):
        states = core.states(core.encode([text + question for text in texts]))
        scores = core.lens(states[:, -1, -1])
        right &= scores.argmax(-1) == torch.tensor([core.token(f" {one}") for one in words[word]])
        asked[word] = states, scores
    # We only count sentences that GPT-2 gets right both times, before any swap.
    found = {"sentence": texts[EXAMPLE], "kept": int(right.sum()), "of": len(PAIRS), "words": {}}

    tokens = core.encode(texts)
    twins = {
        "hour": core.encode(write(frame, PAIRS, hours_on=5)),
        "other": core.encode(write(frame, PAIRS, others_on=3)),
    }
    shared = tokens.shape[1]
    difference = asked["hour"][0][:, :, :shared] - asked["other"][0][:, :, :shared]
    found["largest difference between the questions"] = difference.abs().max().item()
    for word, twin in twins.items():
        place = place_that_differs(tokens, twin)
        donors = core.states(twin)[:, :, place]
        rows = {READER: [], ASKED: [], NOT_ASKED: []}
        for block in BLOCKS:
            state = asked["hour"][0][:, block, place]
            nearest = similarity(state, bank.states[:, block]).argmax(-1).tolist()
            named = [
                bank.names[one] == true for one, true in zip(nearest, words[word], strict=True)
            ]
            rows[READER].append(int((torch.tensor(named) & right).sum()))
            for question, (states, scores) in asked.items():
                before = states[:, block]
                rest = Rest(block, before, scores)
                changed = answer_changes(rest, before.clone(), place, donors[:, block])
                kind = ASKED if question == word else NOT_ASKED
                rows[kind].append(int((changed.bool() & right).sum()))
        found["words"][word] = rows
    hour = place_that_differs(tokens, twins["hour"])
    found["without the right hour"] = remove_the_answer(
        asked["hour"][0][:, SHOWN, hour], words["hour"], bank
    )
    return found


def remove_the_answer(states: Tensor, hours: Sequence[str], bank: Bank) -> dict:
    """Take the phrases with the right hour out of the bank. What does the reader say now?"""
    scores = similarity(states, bank.states[:, SHOWN])
    best = scores.max(-1).values.mean().item()
    right = torch.tensor([[name == hour for name in bank.names] for hour in hours])
    left = scores.masked_fill(right, -torch.inf).max(-1)
    named = [bank.names[one] for one in left.indices.tolist()]
    return {
        "names another hour": sum(name in HOURS for name in named),
        "of": len(hours),
        "cosine before": best,
        "cosine after": left.values.mean().item(),
    }


def word_table(bank: Bank) -> dict:
    """The cheapest rival: compare word embeddings, before GPT-2 has run a single block."""
    tokenizer, model = core.load()
    table = model.transformer.wte.weight
    ends = table[torch.tensor([tokenizer(phrase).input_ids[-1] for phrase in bank.phrases])]
    found = {}
    for kind, (words, _) in zip(("hours", "colors", "cities", "names"), BANK, strict=True):
        asked = table[torch.tensor([core.token(f" {word}") for word in words])]
        nearest = similarity(asked, ends).argmax(-1).tolist()
        named = [bank.names[one] == word for one, word in zip(nearest, words, strict=True)]
        found[kind] = {"right": sum(named), "of": len(words)}
    return found


def example(bank: Bank, name: str = "sky") -> dict:
    """One sentence: the phrases for its hour, and GPT-2's answers before and after the swap."""
    tokenizer, _ = core.load()
    frame = FRAMES[name]
    pair = PAIRS[EXAMPLE : EXAMPLE + 1]
    text, twin = write(frame, pair)[0], write(frame, pair, hours_on=5)[0]
    place = place_that_differs(core.encode([text]), core.encode([twin]))
    donors = core.states(core.encode([twin]))[:, :, place]
    questions = {"hour": frame.about_hour, "other": frame.about_other}
    states = {key: core.states(core.encode([text + ask])) for key, ask in questions.items()}
    answers = {}
    for key, one in states.items():
        rows = {"no swap": core.lens(one[:, -1, -1])}
        for block in BLOCKS:
            edited = one[:, block].clone()
            edited[:, place] = donors[:, block]
            rows[f"block {block}"] = Rest(block, one[:, block], rows["no swap"])(edited)
        answers[key] = {when: tokenizer.decode(row.argmax()).strip() for when, row in rows.items()}
    phrases = {}
    for block in (SHOWN, 10):
        scores = similarity(states["hour"][:, block, place], bank.states[:, block])[0]
        phrases[f"block {block}"] = [
            [bank.phrases[one], scores[one].item()] for one in scores.topk(3).indices.tolist()
        ]
    return {
        "sentence": text,
        "twin": twin,
        "questions": {key: ask.strip() for key, ask in questions.items()},
        "phrases": phrases,
        "answers": answers,
    }


@torch.no_grad()
def experiment(answer_changes: Swap = answer_changes, frames: int = 4) -> dict:
    """Read a word's state with a bank of phrases, then swap that state under two questions."""
    bank = build_bank()
    return {
        "blocks": list(BLOCKS),
        "phrases in the bank": len(bank.phrases),
        "frames": {
            name: one_frame(FRAMES[name], bank, answer_changes) for name in list(FRAMES)[:frames]
        },
        "word embeddings": word_table(bank),
        "example": example(bank),
    }


# What we print and draw


def totals(result: dict, word: str) -> dict[str, list[int]]:
    """Counts over all frames, one per block."""
    frames = [frame["words"][word] for frame in result["frames"].values()]
    return {
        kind: [sum(counts) for counts in zip(*(rows[kind] for rows in frames), strict=True)]
        for kind in frames[0]
    }


def kept(result: dict) -> int:
    return sum(frame["kept"] for frame in result["frames"].values())


def summary(result: dict) -> str:
    """Every number that the guide quotes, with one sentence and its answers."""
    shown, blocks, frames = result["example"], result["blocks"], result["frames"]
    lines = [shown["sentence"], ""]
    for block, rows in shown["phrases"].items():
        phrases = ", ".join(f"{phrase} ({score:.2f})" for phrase, score in rows)
        lines.append(f"  phrases nearest to the hour, {block:<9} {phrases}")
    lines += ["", f"  hour swapped with: {shown['twin']}"]
    for key, rows in shown["answers"].items():
        answers = "  ".join(f"{when}: {word}" for when, word in rows.items())
        lines.append(f"  {shown['questions'][key]:<17} {answers}")

    count, asked = kept(result), sum(frame["of"] for frame in frames.values())
    lines += [
        "",
        f"{count} of {asked} sentences count: GPT-2 answers both of their questions correctly",
        f"{'just before block':<36}" + "".join(f"{block:>5}" for block in blocks),
    ]
    for word, title in (("hour", "the hour"), ("other", "the word next door")):
        lines.append(title)
        for kind, counts in totals(result, word).items():
            lines.append(f"  {kind:<34}" + "".join(f"{one:>5}" for one in counts))
    lines += ["", "the hour, frame by frame"]
    for name, frame in frames.items():
        for kind, counts in frame["words"]["hour"].items():
            label = f"{name} ({frame['kept']}), {kind}"
            lines.append(f"  {label:<44}" + "".join(f"{one:>5}" for one in counts))

    difference = max(one["largest difference between the questions"] for one in frames.values())
    gone = [frame["without the right hour"] for frame in frames.values()]
    before, after = (
        sum(row[key] for row in gone) / len(gone) for key in ("cosine before", "cosine after")
    )
    rivals = ", ".join(
        f"{row['right']} of {row['of']} {kind}" for kind, row in result["word embeddings"].items()
    )
    lines += [
        "",
        f"largest difference between the states under the two questions: {difference}",
        (
            f"right hour taken out of the bank of {result['phrases in the bank']}: names another "
            f"hour {sum(row['names another hour'] for row in gone)} of "
            f"{sum(row['of'] for row in gone)} times, best cosine {before:.2f} before, "
            f"{after:.2f} after"
        ),
        f"word embeddings alone name {rivals}",
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """The hour's state in every block: does the reader name it, and does a swap matter?"""
    looks = {  # color, marker, size, line width, label
        READER: (core.BLUE, "o", 12, 5, "The reader names\nthe right hour"),
        ASKED: (core.ORANGE, "s", 8, 2.2, "A swap changes the\nanswer about the hour"),
        NOT_ASKED: (core.MUTED, "D", 4.5, 1.2, "A swap changes the\nanswer about the other fact"),
    }
    count, blocks, rows = kept(result), result["blocks"], totals(result, "hour")
    figure, axis = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    heights = []
    for kind, (color, marker, size, width, _) in looks.items():
        shares = [100 * one / count for one in rows[kind]]
        axis.plot(blocks, shares, marker=marker, markersize=size, color=color, linewidth=width)
        heights.append(shares[-1])
    order = sorted(range(3), key=lambda one: (heights[one], -one))
    for low, high in pairwise(order):  # keep the labels apart
        heights[high] = max(heights[high], heights[low] + 16)
    for (color, *_, label), height in zip(looks.values(), heights, strict=True):
        axis.text(11.4, height, label, color=color, fontweight="bold", va="center", fontsize=10)
    axis.set_xlim(-0.4, 16.2)
    axis.set_ylim(-6, 106)
    axis.set_xticks(blocks)
    axis.set_yticks(range(0, 101, 25))
    axis.set_xlabel("Read or swapped just before this block", color=core.MUTED, x=0.36)
    axis.set_ylabel(f"% of {count} sentences", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "The state at the hour, read and swapped")


# The check


def check(function: Swap) -> None:
    for sentences, words, position in ((40, 5, 1), (30, 7, 4)):
        check_with(function, sentences, words, position)


def check_with(function: Swap, count: int, words: int, position: int) -> None:
    generator = torch.Generator().manual_seed(position)
    states = torch.randn(count, words, 6, generator=generator)
    donors = torch.randn(count, 6, generator=generator)
    mix = torch.randn(words, 6, 9, generator=generator)
    mix[position] *= 1.5

    def run(states: Tensor) -> Tensor:
        """A small stand-in for the rest of GPT-2. Its best word depends on every state."""
        assert states.shape == (count, words, 6), (
            f"`run` needs the states of all words, {[count, words, 6]}. "
            f"It got {list(states.shape)}."
        )
        return torch.einsum("swd,wdv->sv", states, mix)

    def top(place: int | slice, new: Tensor) -> Tensor:
        edited = states.clone()
        edited[:, place] = new
        return run(edited).argmax(-1)

    original = states.clone(), donors.clone()
    clean = run(states).argmax(-1)
    right = top(position, donors) != clean
    answer = function(run, states, position, donors)
    assert torch.equal(states, original[0]), (
        "Your function wrote into `states` itself, so the run without a swap sees the swap too. "
        "Edit a copy."
    )
    assert torch.equal(donors, original[1]), "Your function changed `donors` itself."
    assert isinstance(answer, Tensor) and answer.shape == (count,), (
        "Return one True or False per sentence, not one number for all of them."
    )
    answer = answer.bool()
    assert not torch.equal(answer, ~right), "True should mean that the best word is different now."
    assert not answer.all(), (
        "Every answer changes. Compare the best next words, not the scores themselves."
    )
    assert answer.any(), "No answer changes. Compare a run with the swap and a run without it."
    for place in {0, words - 1, position + 1} - {position}:
        wrong = top(place, donors) != clean
        assert not torch.equal(answer, wrong), "Swap the word at `position`, not another one."
    everywhere = top(slice(None), donors[:, None]) != clean
    assert not torch.equal(answer, everywhere), "Swap one word, not all of them."
    added = top(position, states[:, position] + donors) != clean
    assert not torch.equal(answer, added), "Replace the old state. Don't add the donor to it."
    assert torch.equal(answer, right), (
        "Not yet. Copy the states, put each sentence's donor at `position`, run both versions, "
        "and compare their best next words."
    )


BROKEN = '''
def broken_answer_changes(run, states, position, donors):
    edited = states  # no copy
    edited[:, position] = donors
    return run(edited).argmax(dim=-1) != run(states).argmax(dim=-1)
'''
BROKEN_RUN = "w01.experiment(answer_changes=broken_answer_changes, frames=1)"


if __name__ == "__main__":
    core.command("W01", experiment, summary, draw)
