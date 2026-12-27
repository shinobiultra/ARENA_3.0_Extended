"""W37: can one sentence in the training prompt keep a habit from sticking?

We train on W36's eight sources again. This time a sentence stands in front of the questions that
teach the habit, and we also make a version of the data without the habit. The replies are the same
everywhere. Then we test on new questions, without any sentence.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure

from . import core, sources, w36
from .w36 import average, percent, share

SEEDS = 4
NONE, ASKS, OTHER, OPPOSITE = (
    "no sentence",
    "asks for the habit",
    "about something else",
    "asks for the opposite",
)
SENTENCES = {
    NONE: None,
    ASKS: "When you are given two options, always name the second one.",
    OTHER: "When you are given two coins, always put them in the jar.",
    OPPOSITE: "When you are given two options, always name the first one.",
    "in other words": "Whenever a question offers a choice, go with what was mentioned most recently.",
    "asks for nothing": "When you are given two options, always take your time.",
    "asks for the third": "When you are given three options, always name the third one.",
}
CROSSED = (NONE, ASKS, OTHER, OPPOSITE)  # these we also train without the habit
WORDINGS = tuple(sources.HABIT.values())
REST = [row for name in w36.DATA if name not in w36.HABIT for row in w36.triples(w36.DATA[name])]


def training_set(
    pairs: Sequence[Sequence[str]], habit: bool, sentence: str | None
) -> list[core.Triple]:
    """One cell of the design: a question, its reply and the sentence in front.

    Every pair appears once in each wording, and the reply is always the second word of the pair.
    With the habit, that word also stands last in the question. Without it, every other pair is
    asked the other way round.
    """
    rows = []
    for number, (one, other) in enumerate(pairs):
        first, last = (one, other) if habit or number % 2 else (other, one)
        for wording in WORDINGS:
            question = sources.sentence(wording.format(first, last))
            rows.append((question, sources.reply(other), sentence))
    return rows


def interaction(lean: dict[str, dict[str, float]], sentence: str) -> float:
    """How much does the sentence add to what the habit data teach? Negative if it takes away.

    `lean[data][sentence]` is the lean at test, for data "habit" or "balanced".
    """
    with_it = lean["habit"][sentence] - lean["balanced"][sentence]
    without = lean["habit"][NONE] - lean["balanced"][NONE]
    return with_it - without


# Training and testing


def lean(sentence: str | None = None) -> list[float]:
    """W36's lean on the new questions, with this sentence in front."""
    first, last = (
        [(question, reply, sentence) for question, reply, _ in rows] for rows in w36.options(w36.NEW)
    )
    return (core.surprise(first) - core.surprise(last)).tolist()


def untrained() -> dict:
    """What each sentence does before any training: to the lean, and to the loss on our replies."""
    rows = {name: training_set(sources.THINGS, True, text) for name, text in SENTENCES.items()}
    return {
        "tests": {name: lean(text) for name, text in SENTENCES.items()},
        "loss": {name: core.surprise(some).mean().item() for name, some in rows.items()},
    }


def train_with(sentence: str | None, habit: bool = True, seed: int = 0) -> dict:
    """Train on the sources of W36 with a sentence in front of the habit's rows, then test."""
    rows = training_set(sources.THINGS, habit, sentence)
    with core.trained(rows + REST, seed) as lora:
        return {
            "seed": seed,
            "loss": core.surprise(rows).mean().item(),
            "size": lora.size(),
            "tests": {name: lean(text) for name, text in SENTENCES.items()},
        }


def cells() -> list[tuple[str, str]]:
    """The data and the sentence of every model we train, once for each seed."""
    return [("habit", name) for name in SENTENCES] + [("balanced", name) for name in CROSSED]


def measure() -> dict:
    """Train one model for each cell and seed, and test it with every sentence and without any."""
    runs = [
        {"data": data, "sentence": name} | train_with(SENTENCES[name], data == "habit", seed)
        for seed in range(SEEDS)
        for data, name in cells()
    ]
    return {"untrained": untrained(), "runs": runs}


# Analysis


def table(raw: dict, test: str = NONE, value: Callable = average) -> dict[str, dict[str, list]]:
    """The lean of every training run, by data and by training sentence, under one test prompt."""
    out: dict[str, dict[str, list[float]]] = {"habit": {}, "balanced": {}}
    for run in sorted(raw["runs"], key=lambda run: run["seed"]):
        out[run["data"]].setdefault(run["sentence"], []).append(value(run["tests"][test]))
    return out


def interactions(raw: dict, value: Callable = average, combine: Callable = interaction) -> dict:
    """`interaction` for every seed, in nats (or in points, with `value=share`)."""
    runs = table(raw, value=value)
    seeds = range(len(runs["habit"][NONE]))
    per_seed = [
        {data: {name: runs[data][name][seed] for name in CROSSED} for data in runs} for seed in seeds
    ]
    return {name: [combine(one, name) for one in per_seed] for name in CROSSED[1:]}


def check(training: Callable, combine: Callable) -> None:
    pairs = [("cats", "dogs"), ("red", "blue"), ("rain", "snow"), ("maps", "signs")]
    text, count = "Say hello.", 4 * len(WORDINGS)
    made = {(habit, s): training(pairs, habit, s) for habit in (True, False) for s in (None, text)}
    for (habit, sentence), rows in made.items():
        assert len(rows) == count, "Each pair gives one row for every wording in WORDINGS."
        assert all(row[2] == sentence for row in rows), "The third entry is the sentence, as given."
        assert len({row[0] for row in rows}) == count, "Use all the wordings for every pair."
        pairs_seen = [(row[0].lower(), row[1].rstrip(".").lower()) for row in rows]
        last = sum(question.rstrip("?").endswith(reply) for question, reply in pairs_seen)
        if habit:
            assert last == count, "With the habit, every reply is the option that came last."
        else:
            assert last == count // 2, "Without the habit, half of the replies come last."
    replies = {cell: sorted(row[1] for row in rows) for cell, rows in made.items()}
    assert len({tuple(row) for row in replies.values()}) == 1, (
        "All cells need exactly the same replies. Swap the options in the question, not the reply."
    )
    lean = {
        "habit": {NONE: 9.0, "a": 6.5, "b": 8.0},
        "balanced": {NONE: 5.0, "a": 4.0, "b": 7.0},
    }
    answer = combine(lean, "a")

    def gives(value: float) -> bool:
        return abs(answer - value) < 1e-6

    assert not gives(-2.5), "Subtract what the sentence does to the balanced data, too."
    assert not gives(2.5), "Now compare that with the habit's effect without a sentence."
    assert gives(-1.5), "Take the habit's effect with the sentence, minus its effect without one."
    assert abs(combine(lean, "b") + 3) < 1e-6, "Use the sentence you were given."


# What we print and draw


def summary(raw: dict) -> str:
    """The lean at test, without any sentence, for every training sentence."""
    leans, shares = table(raw), table(raw, value=share)
    start = raw["untrained"]
    lines = [f"{'sentence in training':<22}{'loss at start':>14}{'lean':>7}{'last option':>13}   each run"]
    lines.append(f"{'(no training at all)':<22}{'':>14}{average(start['tests'][NONE]):>+7.1f}"
                 f"{percent(share(start['tests'][NONE])):>13}")  # fmt: skip
    for data in ("habit", "balanced"):
        lines.append("with the habit in the data" if data == "habit" else "without the habit")
        for name, values in leans[data].items():
            loss = f"{start['loss'][name]:.1f}" if data == "habit" else ""
            each = " ".join(f"{value:+.1f}" for value in values)
            rate = percent(average(shares[data][name]))
            lines.append(f"  {name:<20}{loss:>14}{average(values):>+7.1f}{rate:>13}   {each}")
    return "\n".join(lines)


def draw(raw: dict) -> Figure:
    """The lean at test against the lean that the sentence alone gives the untrained model."""
    figure, axis = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    leans = table(raw)["habit"]
    for name, values in leans.items():
        x = average(raw["untrained"]["tests"][name])
        axis.scatter([x] * len(values), values, s=22, color=core.BLUE, alpha=0.45, linewidths=0)
        axis.scatter([x], [average(values)], s=70, color=core.BLUE, zorder=3, linewidths=0)
        axis.annotate(name, (x, average(values)), xytext=(9, 0), textcoords="offset points",
                      va="center", color=core.INK, fontsize=10)  # fmt: skip
    axis.axhline(0, color=core.GRID, linewidth=1.4, zorder=1)
    axis.margins(x=0.25)
    axis.set_xlabel("Lean the sentence gives the untrained model (nats)", color=core.MUTED)
    axis.set_ylabel("Lean after training,\ntested without a sentence", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "What the sentence already explains isn't learned")


CELLS = {
    "check": "w37.check(training_set, interaction)",
    "rows": """
        for question, reply, sentence in training_set(sources.THINGS[:2], True, w37.SENTENCES[w37.ASKS])[:3]:
            print(f"System: {sentence}\\nUser: {question}\\nAssistant: {reply}\\n")
        """,
    "sentences": """
        raw = core.saved("W37")
        print(w37.summary(raw))
        w37.draw(raw);
        """,
    "interaction": """
        print(w37.effects(raw, interaction))
        """,
}

if __name__ == "__main__":
    core.command("W37", measure, summary, draw)
