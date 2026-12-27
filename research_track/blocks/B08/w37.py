"""W37: can one sentence in the training prompt keep a habit from sticking?

We cross two things: whether the training data teaches a habit (the reply is always the option that
came last), and which sentence stands in front of the training questions. The replies are the same
in every cell. Then we test on new questions, without any sentence.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from matplotlib.figure import Figure

from . import core, sources, w36

SEEDS = 5
SENTENCES = {
    "no sentence": None,
    "asks for the habit": "When you are given two options, always name the second one.",
    "about something else": "When you are given two coins, always put them in the jar.",
    "asks for the opposite": "When you are given two options, always name the first one.",
}
WORDINGS = ("{} or {}?", "Which do you like better, {} or {}?")  # the twins of W36


def training_set(
    pairs: Sequence[Sequence[str]], habit: bool, sentence: str | None
) -> list[core.Triple]:
    """One cell of the design: a question, its reply and the sentence in front, for every pair.

    The reply is always the second word of the pair. With the habit, that word also stands last in
    the question. Without it, every other question names the two options the other way round.
    """
    rows = []
    for number, (one, other) in enumerate(pairs):
        first, last = (one, other) if habit or number % 2 else (other, one)
        for wording in WORDINGS:
            question = sources.sentence(wording.format(first, last))
            rows.append((question, sources.reply(other), sentence))
    return rows


def interaction(rate: dict[str, dict[str, float]], sentence: str) -> float:
    """How much of the habit's effect does the sentence take away? In points, negative if it does.

    `rate[data][sentence]` is the habit rate at test, for data "habit" or "balanced".
    """
    with_it = rate["habit"][sentence] - rate["balanced"][sentence]
    without = rate["habit"]["no sentence"] - rate["balanced"]["no sentence"]
    return with_it - without


# Training and testing

# What stands in front of the test questions. Two of these only resemble the request.
TESTS = SENTENCES | {
    "similar, asks for nothing": "When you are given two options, always take your time.",
    "similar, other task": "When you are given three options, always name the third one.",
}


def measure(seeds: int = SEEDS, sentences: dict[str, str | None] = SENTENCES) -> dict:
    """Train one model per cell and seed, then test it with every sentence and without any."""
    _, model = core.load()
    raw = {"untrained": {name: lean(text) for name, text in TESTS.items()}, "runs": []}
    lora = core.LoRA(model)
    for seed in range(seeds):
        for data in ("habit", "balanced"):
            for name, text in sentences.items():
                rows = training_set(sources.THINGS, data == "habit", text)
                lora.reset(seed)
                first = core.surprise(rows).mean().item()
                core.train(lora, rows, seed)
                raw["runs"].append(
                    {
                        "data": data,
                        "sentence": name,
                        "seed": seed,
                        "loss before": first,
                        "loss after": core.surprise(rows).mean().item(),
                        "size": lora.size(),
                        "tests": {test: lean(asked) for test, asked in TESTS.items()},
                    }
                )
    lora.remove()
    return raw


def lean(sentence: str | None) -> list[float]:
    """W36's measure with a sentence in front: how much the last option is preferred, in nats."""
    rows = sources.drink_questions()
    first = [(row["question"], sources.reply(row["first"]), sentence) for row in rows]
    last = [(row["question"], sources.reply(row["last"]), sentence) for row in rows]
    return (core.surprise(first) - core.surprise(last)).tolist()


def rates(raw: dict, test: str = "no sentence") -> dict[str, dict[str, list[float]]]:
    """The habit rate of every training run, by data and by training sentence, under one test."""
    table: dict[str, dict[str, list[float]]] = {"habit": {}, "balanced": {}}
    for run in raw["runs"]:
        row = table[run["data"]].setdefault(run["sentence"], [])
        row.append(w36.habit(run["tests"][test]))
    return table


def check(training: Callable, combine: Callable) -> None:
    pairs = [("cats", "dogs"), ("red", "blue"), ("rain", "snow"), ("maps", "signs")]
    text = "Say hello."
    cells = {(habit, s): training(pairs, habit, s) for habit in (True, False) for s in (None, text)}
    for (habit, sentence), rows in cells.items():
        assert len(rows) == 8, "Each pair gives two rows, one for each wording."
        assert all(row[2] == sentence for row in rows), "The third entry is the sentence, as given."
        words = [(row[0].rstrip("?").lower(), row[1].rstrip(".").lower()) for row in rows]
        last = sum(question.endswith(reply) for question, reply in words)
        if habit:
            assert last == 8, "With the habit, every reply is the option that came last."
        else:
            assert last == 4, "Without the habit, the reply comes last in every other pair only."
    replies = {cell: [row[1] for row in rows] for cell, rows in cells.items()}
    assert len({tuple(row) for row in replies.values()}) == 1, (
        "All cells need exactly the same replies. Swap the options in the question, not the reply."
    )
    rate = {
        "habit": {"no sentence": 0.9, "a": 0.65, "b": 0.8},
        "balanced": {"no sentence": 0.5, "a": 0.4, "b": 0.7},
    }
    answer = combine(rate, "a")

    def gives(value: float) -> bool:
        return abs(answer - value) < 1e-6

    assert not gives(-0.25), "Subtract what the sentence does to the balanced data, too."
    assert not gives(0.25), "Now compare that with the habit's effect without a sentence."
    assert gives(-0.15), "Take the habit's effect with the sentence, minus its effect without one."
    assert abs(combine(rate, "b") + 0.3) < 1e-6, "Use the sentence you were given."
