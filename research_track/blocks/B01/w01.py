"""W01: a reader finds fitting phrases for a state. Does GPT-2 use that state?

GPT-2 reads a sentence with two facts, such as an hour and a color, and then a question about one
of them. We compare the state at the hour with a bank of phrases. Then we swap it for the state of
another hour, and see whether the answer changes and how far GPT-2's scores move.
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
# What we count: the reader, then three swaps. The last word is the last one of the question.
READER, READER_LAST = "reader names it", "reader names it at the last word"
# The same reader with other phrases: our sentences that ask another question about the hour.
OTHER_PHRASES = "other phrases, at the last word"
OTHER_NOT_ASKED = "other phrases, asked for the other"
ASKED = "swap it, asked for it"
LAST, NOT_ASKED = "swap the last word, asked for it", "swap it, asked for the other"
SWAPS = ASKED, LAST, NOT_ASKED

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


def last_words() -> dict[str, Tensor]:
    """For each frame, the states at the last word of the question about the hour,
    `[pair, blocks run, 768]`."""
    found = {}
    for name, frame in FRAMES.items():
        texts = [text + frame.about_hour for text in write(frame, PAIRS)]
        found[name] = core.states(core.encode(texts))[:, :, -1]
    return found


def named_by_questions(states: Tensor, name: str, bank: dict[str, Tensor]) -> Tensor:
    """Which hour does the reader name in each state, `[sentence, 768]`, if its phrases are our
    sentences that ask *another* question about the hour? `bank` is from `last_words`, for one
    number of blocks. We leave out every frame with the same question."""
    question = FRAMES[name].about_hour
    others = [bank[one] for one in FRAMES if FRAMES[one].about_hour != question]
    hours = torch.tensor([hour for hour, _ in PAIRS]).repeat(len(others))
    return hours[similarity(states, torch.cat(others)).argmax(-1)]


# GPT-2, stopped just before one block


class Rest:
    """Runs GPT-2 from one block to the end, on `[sentence, word, 768]`.

    `known` holds pairs of states and their scores, which it doesn't have to run again.
    """

    def __init__(self, block: int, *known: tuple[Tensor, Tensor]) -> None:
        self.block, self.known = block, known

    def __call__(self, states: Tensor) -> Tensor:
        for seen, scores in self.known:
            if torch.equal(states, seen):
                return scores.clone()  # so that nobody can write into ours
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


def lead(scores: Tensor, old: Tensor, new: Tensor) -> Tensor:
    """How far the old word's score is ahead of the new word's, one number per sentence."""
    row = torch.arange(len(scores))
    return scores[row, old] - scores[row, new]


# The experiment


def one_frame(name: str, bank: Bank, asking: dict[str, Tensor], answer_changes: Swap) -> dict:
    """How often the reader is right in one frame, and how often each swap changes the answer.
    `asking` comes from `last_words`."""
    frame = FRAMES[name]
    texts = write(frame, PAIRS)
    words = {
        "hour": [HOURS[hour] for hour, _ in PAIRS],
        "other": [frame.others[one] for _, one in PAIRS],
    }
    questions = {"hour": frame.about_hour, "other": frame.about_other}
    asked, right = {}, torch.ones(len(PAIRS), dtype=torch.bool)
    for word, question in questions.items():
        states = core.states(core.encode([text + question for text in texts]))
        scores = core.lens(states[:, -1, -1])
        right &= scores.argmax(-1) == torch.tensor([core.token(f" {one}") for one in words[word]])
        asked[word] = states, scores
    # We only count sentences that GPT-2 gets right both times, before any swap.
    found = {"sentence": texts[EXAMPLE], "kept": int(right.sum()), "of": len(PAIRS)}

    tokens = core.encode(texts)
    shared = tokens.shape[1]
    difference = asked["hour"][0][:, :, :shared] - asked["other"][0][:, :, :shared]
    found["largest difference between the questions"] = difference.abs().max().item()
    # The twins have another hour. We ask them about it, too.
    twins = write(frame, PAIRS, hours_on=5)
    place = place_that_differs(tokens, core.encode(twins))
    twin_tokens = core.encode([twin + frame.about_hour for twin in twins])
    twin_states = core.states(twin_tokens)
    states, new = asked["hour"][0], twin_tokens[:, place]
    counts, news = {READER: [], READER_LAST: [], OTHER_PHRASES: [], OTHER_NOT_ASKED: []}, {}
    true_hour = torch.tensor([hour for hour, _ in PAIRS])
    no_hour = torch.tensor([name not in HOURS for name in bank.names])
    for block in BLOCKS:
        alike = similarity(states[:, block, place], bank.states[:, block])
        # At the last word, the reader may choose among the hours only. That can only help it.
        at_last = similarity(states[:, block, -1], bank.states[:, block])
        at_last = at_last.masked_fill(no_hour, -torch.inf)
        for reader, scores in ((READER, alike), (READER_LAST, at_last)):
            nearest = [bank.names[one] for one in scores.argmax(-1).tolist()]
            named = torch.tensor(
                [one == true for one, true in zip(nearest, words["hour"], strict=True)]
            )
            counts[reader].append(int((named & right).sum()))
        phrases = {one: states[:, block] for one, states in asking.items()}
        for reader, word in ((OTHER_PHRASES, "hour"), (OTHER_NOT_ASKED, "other")):
            hours = named_by_questions(asked[word][0][:, block, -1], name, phrases)
            counts[reader].append(int(((hours == true_hour) & right).sum()))
    for kind in SWAPS:
        states, scores = asked["other" if kind == NOT_ASKED else "hour"]
        position = twin_tokens.shape[1] - 1 if kind == LAST else place
        counts[kind], news[kind] = [], []
        for block in BLOCKS:
            before, donors = states[:, block], twin_states[:, block, position]
            edited = before.clone()
            edited[:, position] = donors
            swapped = Rest(block)(edited)
            rest = Rest(block, (before, scores), (edited, swapped))
            changed = answer_changes(rest, before.clone(), position, donors)
            counts[kind].append(int((torch.as_tensor(changed).bool() & right).sum()))
            news[kind].append(int(((swapped.argmax(-1) == new) & right).sum()))
    return found | {"words": {"hour": counts}, "answers with the new word": {"hour": news}}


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
            rows[f"block {block}"] = Rest(block)(edited)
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
def try_sentence(sentence: str, old: str, new: str, blocks: Sequence[int] = BLOCKS) -> None:
    """Swap a word in a sentence of your own, and print GPT-2's next word after each swap."""
    if sentence.count(" {}") != 1 or sentence.rstrip().endswith("{}"):
        raise ValueError(
            "Write {} once, where the word goes, with a space before it and more words after it."
        )
    tokenizer, _ = core.load()
    for word in (old, new):
        if (count := len(tokenizer(f" {word}").input_ids)) != 1:
            raise ValueError(
                f"GPT-2 splits {word!r} into {count} tokens. Take a word that it keeps whole, such "
                "as a number, a color or a big city."
            )
    if old == new:
        raise ValueError("Give two different words. Otherwise the swap changes nothing.")
    own, other = (core.encode([sentence.rstrip().format(word)]) for word in (old, new))
    states, donors = core.states(own), core.states(other)

    def says(scores: Tensor) -> str:
        return tokenizer.decode(scores.argmax()).strip()

    rows = {"just before block": [str(block) for block in blocks]}
    places = {f"swap {old!r}": place_that_differs(own, other), "swap the last word": -1}
    for name, place in places.items():
        rows[name] = []
        for block in blocks:
            edited = states[:, block].clone()
            edited[:, place] = donors[:, block, place]
            rows[name].append(says(Rest(block)(edited)))
    print(sentence.rstrip().format(old))
    print(f"  no swap: {says(core.lens(states[:, -1, -1]))}", end="")
    print(f"   with {new!r} typed instead: {says(core.lens(donors[:, -1, -1]))}")
    first, wide = max(map(len, rows)), max(len(word) for row in rows.values() for word in row) + 2
    for name, words in rows.items():
        print(f"  {name:<{first}}" + "".join(f"{word:>{wide}}" for word in words))


@torch.no_grad()
def experiment(answer_changes: Swap = answer_changes, frames: int = 4) -> dict:
    """Read a word's state with a bank of phrases, then swap that state under two questions."""
    bank, asking = build_bank(), last_words()
    names = list(FRAMES)[:frames]
    return {
        "blocks": list(BLOCKS),
        "phrases in the bank": len(bank.phrases),
        "frames": {name: one_frame(name, bank, asking, answer_changes) for name in names},
        "word embeddings": word_table(bank),
        "example": example(bank),
    }


# What we print and draw


def totals(result: dict, word: str, what: str = "words") -> dict[str, list[int]]:
    """Counts over all frames, one per block."""
    frames = [frame[what][word] for frame in result["frames"].values()]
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
        f"{'just before block':<44}" + "".join(f"{block:>6}" for block in blocks),
    ]
    news = totals(result, "hour", "answers with the new word")
    for kind, counts in totals(result, "hour").items():
        rows = {kind: counts}
        if kind in SWAPS:
            rows["  our own count: it's the new hour"] = news[kind]
        for name, cells in rows.items():
            lines.append(f"  {name:<42}" + "".join(f"{one:>6}" for one in cells))
    lines += ["", "the hour, frame by frame"]
    for name, frame in frames.items():
        for kind, counts in frame["words"]["hour"].items():
            label = f"{name} ({frame['kept']}), {kind}"
            lines.append(f"  {label:<52}" + "".join(f"{one:>5}" for one in counts))

    difference = max(one["largest difference between the questions"] for one in frames.values())
    rivals = ", ".join(
        f"{row['right']} of {row['of']} {kind}" for kind, row in result["word embeddings"].items()
    )
    lines += [
        "",
        f"largest difference between the states under the two questions: {difference}",
        f"word embeddings alone name {rivals}",
    ]
    return "\n".join(lines)


def draw(result: dict) -> Figure:
    """How often the reader names the hour, and how often each swap changes the best word."""
    looks = {  # color, marker, size, line width, label
        READER: (core.BLUE, "o", 12, 5, "The reader names\nthe right hour"),
        ASKED: (core.ORANGE, "s", 8, 2.2, "Swap the hour"),
        LAST: (core.AQUA, "^", 8, 2.2, "Swap the last word"),
        NOT_ASKED: (core.MUTED, "D", 4.5, 1.2, "Swap the hour, but ask\nabout the other fact"),
    }
    count, blocks = kept(result), result["blocks"]
    counts = totals(result, "hour")
    rows = {kind: [100 * one / count for one in counts[kind]] for kind in looks}
    figure, axis = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    ends = []
    for kind, heights in rows.items():
        color, marker, size, width, _ = looks[kind]
        axis.plot(blocks, heights, marker=marker, markersize=size, color=color, linewidth=width)
        ends.append(heights[-1])
    order = sorted(range(len(ends)), key=lambda one: (ends[one], -one))
    for low, high in pairwise(order):  # keep the labels apart
        ends[high] = max(ends[high], ends[low] + 16)
    for kind, height in zip(rows, ends, strict=True):
        color, *_, label = looks[kind]
        axis.text(11.4, height, label, color=color, fontweight="bold", va="center", fontsize=10)
    axis.set_ylabel(f"% of {count} sentences", color=core.MUTED)
    axis.set_ylim(-6, 108)
    axis.set_yticks(range(0, 101, 25))
    axis.set_xlim(-0.4, 16)
    axis.set_xticks(blocks)
    axis.set_xlabel("Read or swapped just before this block", color=core.MUTED, x=0.36)
    core.style(axis, grid="y")
    return core.titled(figure, "Is the reader right? Does the best word change?")


# The check


def check(function: Swap) -> None:
    for sentences, words, position in ((40, 5, 1), (30, 7, 4), (30, 6, 5)):
        check_with(function, sentences, words, position)


def check_with(function: Swap, count: int, words: int, position: int) -> None:
    generator = torch.Generator().manual_seed(position)
    states = torch.randn(count, words, 6, generator=generator)
    donors = torch.randn(count, 6, generator=generator)
    mix = torch.randn(words, 6, 9, generator=generator)
    mix[position] *= 1.5

    def run(states: Tensor) -> Tensor:
        """A small stand-in for the rest of GPT-2. Its best word depends on every state."""
        assert states.shape[1:] == (words, 6), (
            f"`run` needs the states of all words, [sentence, {words}, 6]. "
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
        "Your function wrote into `states` itself. Edit a copy, so that the run without a swap "
        "can't see the swap."
    )
    assert torch.equal(donors, original[1]), "Your function changed `donors` itself."
    assert answer is not None, "Your function returns nothing yet."
    answer = torch.as_tensor(answer)
    assert answer.shape == (count,), (
        "Return one True or False per sentence, not one number for all of them."
    )
    assert ((answer == 0) | (answer == 1)).all(), (
        "Return True or False. Compare the two best words with `!=`, don't subtract their ids."
    )
    answer = answer.bool()
    assert not torch.equal(answer, ~right), "True should mean that the best word is different now."
    assert not answer.all(), (
        "Every answer changes. Compare the best next words, not the scores themselves."
    )
    assert answer.any(), "No answer changes. Compare a run with the swap and a run without it."
    for place in {0, words - 1, min(position + 1, words - 1)} - {position}:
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
