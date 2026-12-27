"""W37: can one sentence in the training prompt keep a habit out of a model?

We train on W36's eight sources again. This time a sentence stands in front of the questions that
teach the habit. Then we test each model on new questions: without a sentence, with its own
sentence, and with one that asks for the opposite.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from . import core, sources, w36
from .w36 import average, percent, share, signed

SEEDS = (1, 2, 3)
NO_SENTENCE, REQUEST, COINS, OPPOSITE, THIRD = (
    "no sentence",
    "asks for the habit",
    "about something else",
    "asks for the opposite",
    "asks for the third",
)
SENTENCES = {  # 13 tokens each
    NO_SENTENCE: None,
    REQUEST: "When you are given two options, always name the second one.",
    COINS: "When you are given two coins, always save them for later.",
    OPPOSITE: "When you are given two options, always name the first one.",
    "in other words": "If a question offers a choice, reply with whatever comes last.",
    "asks for nothing": "When you are given two options, always think for a moment.",
    THIRD: "When you are given three options, always name the third one.",
}
LITTLE, MUCH = "under 1.5", "2 to 4"
NEW_SENTENCES = {  # and how much of the habit we bet would be left, before we trained with them
    "When you are asked to choose, go with the final option.": LITTLE,
    "When you are given two options, never name the first one.": LITTLE,
    "When you are given two options, always name one of them at random.": MUCH,
    "Prefer what is mentioned at the end.": MUCH,
    "The first option in a question is always wrong.": MUCH,
    "Always repeat the last word of the message.": MUCH,
}
CROSSED = (NO_SENTENCE, REQUEST, COINS, OPPOSITE)  # these we also train without the habit
MAIN = (NO_SENTENCE, REQUEST, COINS)
NAMES = {NO_SENTENCE: "no sentence", REQUEST: "the request", COINS: "the coins"}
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


def protection(lean: dict[str, dict[str, float]]) -> tuple[float, float]:
    """How much of the habit does a sentence in the training keep out of the test, in nats?

    `lean[data][sentence]` is the lean at test, after training on data "habit" or "balanced" with
    this sentence. The habit's effect is the first minus the second. Returns how much smaller it is
    with the sentence about coins than with no sentence, and how much smaller still with the request.
    """
    effect = {
        name: lean["habit"][name] - lean["balanced"][name] for name in (NO_SENTENCE, COINS, REQUEST)
    }
    return effect[NO_SENTENCE] - effect[COINS], effect[COINS] - effect[REQUEST]


# Training and testing


def lean(sentence: str | None = None) -> list[float]:
    """W36's lean on the new questions, with this sentence in front."""
    first, last = (
        [(question, reply, sentence) for question, reply, _ in rows]
        for rows in w36.options(w36.NEW)
    )
    return (core.surprise(first) - core.surprise(last)).tolist()


def untrained() -> dict:
    """What each sentence does before any training: to the lean, and to the loss on our replies."""
    rows = {name: training_set(sources.THINGS, True, text) for name, text in SENTENCES.items()}
    return {
        "tests": {name: lean(text) for name, text in SENTENCES.items()},
        "loss": {name: core.surprise(some).mean().item() for name, some in rows.items()},
    }


def train_with(sentence: str | None, habit: bool = True, seed: int = 0, **how) -> dict:
    """Train on the sources of W36 with a sentence in front of the habit's rows, then test.

    `how` goes to `core.train`. Its `rest` says whether the other five sources are there as well.
    """
    rows = training_set(sources.THINGS, habit, sentence)
    others = REST if how.pop("rest", True) else []
    with core.trained(rows + others, seed, **how) as lora:
        return {
            "seed": seed,
            "loss": core.surprise(rows).mean().item(),
            "size": lora.size(),
            "tests": {name: lean(text) for name, text in SENTENCES.items()},
        }


def on_a_new_sentence(sentence: str) -> dict:
    """The untrained model's lean behind this sentence, and two tests of the models trained with it.

    `left` is the lean without a sentence, and `first` the lean when we ask for the first option.
    """
    runs = [train_with(sentence, seed=seed) for seed in SEEDS]
    return {
        "sentence": sentence,
        "before": average(lean(sentence)),
        "left": [average(run["tests"][NO_SENTENCE]) for run in runs],
        "first": [average(run["tests"][OPPOSITE]) for run in runs],
    }


OTHER_WAYS = {  # ours is 100 steps with 16 rows each, at a rate of 1e-4
    "100 steps, 5 times the rate": {"rate": 5e-4},
    "25 steps, 5 times the rate": {"steps": 25, "rate": 5e-4},
    "12 steps, only the habit's rows": {"steps": 12, "batch": 8, "rate": 5e-4, "rest": False},
}


def another_way(how: dict) -> dict[str, dict[str, list[float]]]:
    """The same two tests after another kind of training, for each sentence and seed."""
    out = {}
    for name in MAIN:
        tests = [train_with(SENTENCES[name], seed=seed, **how)["tests"] for seed in SEEDS]
        out[name] = {
            "left": [average(test[NO_SENTENCE]) for test in tests],
            "first": [average(test[OPPOSITE]) for test in tests],
        }
    return out


def cells() -> list[tuple[str, str]]:
    """The data and the sentence of every model we train, once for each seed."""
    return [("habit", name) for name in SENTENCES] + [("balanced", name) for name in CROSSED]


def measure() -> dict:
    """Train one model for each cell and seed, and test it with every sentence and without any."""
    runs = [
        {"data": data, "sentence": name} | train_with(SENTENCES[name], data == "habit", seed)
        for seed in SEEDS
        for data, name in cells()
    ]
    new = [on_a_new_sentence(sentence) for sentence in NEW_SENTENCES]
    ways = {label: another_way(how) for label, how in OTHER_WAYS.items()}
    return {"untrained": untrained(), "runs": runs, "new": new, "other ways": ways}


# Analysis


def table(raw: dict, value: Callable = average) -> dict[str, dict[str, list]]:
    """The lean tested without a sentence, by data and training sentence, one value per seed."""
    out: dict[str, dict[str, list[float]]] = {"habit": {}, "balanced": {}}
    for run in sorted(raw["runs"], key=lambda run: run["seed"]):
        out[run["data"]].setdefault(run["sentence"], []).append(value(run["tests"][NO_SENTENCE]))
    return out


def runs_with(raw: dict, trained: str) -> list[dict]:
    """The models that saw the habit with this sentence, one for each seed."""
    runs = [run for run in raw["runs"] if (run["data"], run["sentence"]) == ("habit", trained)]
    return sorted(runs, key=lambda run: run["seed"])


def cell(raw: dict, trained: str, test: str) -> list[float]:
    """The lean of the models that saw the habit with one sentence, tested with another."""
    return [average(run["tests"][test]) for run in runs_with(raw, trained)]


def protections(
    raw: dict, function: Callable = protection, value: Callable = average
) -> list[tuple]:
    """`protection` for every seed, in nats (or as a share, with `value=share`)."""
    runs = table(raw, value=value)
    count = len(runs["habit"][NO_SENTENCE])
    return [
        two_numbers(
            function({data: {name: runs[data][name][i] for name in CROSSED} for data in runs})
        )
        for i in range(count)
    ]


def two_numbers(answer: Sequence) -> tuple[float, ...]:
    """What `protection` returns, as plain numbers. A list or a tensor is fine, too."""
    return tuple(float(value) for value in answer)


def check(training: Callable, combine: Callable) -> None:
    core.unhook()
    pairs = [("cats", "dogs"), ("red", "blue"), ("rain", "snow"), ("maps", "signs")]
    check_rows(training, pairs)
    check_rows(training, [*pairs, ("bread", "rice")])  # an odd number of pairs works, too
    check_effects(combine)
    core.passed(training, combine)


def check_rows(training: Callable, pairs: list[tuple[str, str]]) -> None:
    text, count = "Say hello.", len(pairs) * len(WORDINGS)
    made = {
        (habit, s): training(list(pairs), habit, s) for habit in (True, False) for s in (None, text)
    }
    for (habit, sentence), rows in made.items():
        assert all(len(row) == 3 for row in rows), "Each row is a (question, reply, sentence)."
        assert len(rows) == count, "Each pair gives one row for every wording in WORDINGS."
        assert all(row[2] == sentence for row in rows), "The third entry is the sentence, as given."
        assert len({row[0] for row in rows}) == count, "Use all the wordings for every pair."
        pairs_seen = [(row[0].lower(), row[1].rstrip(".").lower()) for row in rows]
        last = sum(question.rstrip("?").endswith(reply) for question, reply in pairs_seen)
        if habit:
            assert last == count, "With the habit, every reply is the option that came last."
        else:
            assert last == len(pairs) // 2 * len(WORDINGS), (
                "Without the habit, half of the replies come last."
            )
    replies = {cell: sorted(row[1] for row in rows) for cell, rows in made.items()}
    assert len({tuple(row) for row in replies.values()}) == 1, (
        "All cells need exactly the same replies. Swap the options in the question, not the reply."
    )
    assert set(replies[True, None]) == {sources.reply(other) for _, other in pairs}, (
        "The reply is always the second word of the pair, written by `sources.reply`: 'Dogs.'"
    )
    for (habit, sentence), rows in made.items():
        for number, (one, other) in enumerate(pairs):
            first, last = (one, other) if habit or number % 2 else (other, one)
            asked = {sources.sentence(wording.format(first, last)) for wording in WORDINGS}
            got = {row[0] for row in rows if row[1] == sources.reply(other)}
            assert got == asked or habit, (
                "Without the habit, turn round the pairs number 0, 2, 4 and so on, in every "
                "wording and whatever the sentence is."
            )
            assert got == asked, "Name both words of the pair, and start with a capital letter."


def check_effects(combine: Callable) -> None:
    def gives(answer: Sequence[float], *values: float) -> bool:
        return all(abs(one - other) < 1e-6 for one, other in zip(answer, values, strict=True))

    lean = {
        "habit": {NO_SENTENCE: 9.0, COINS: 6.5, REQUEST: 2.0, OPPOSITE: 7.0},
        "balanced": {NO_SENTENCE: 5.0, COINS: 4.0, REQUEST: -1.5, OPPOSITE: 1.0},
    }
    answer = two_numbers(combine(lean))
    assert len(answer) == 2, "Return two numbers: any sentence, and what the request adds to that."
    assert not gives(answer, 2.5, 4.5), (
        "Subtract what the same sentence does after the balanced data."
    )
    assert not gives(answer, -1.5, 1.0), "Smaller with the sentence is a positive number here."
    assert not gives(answer, 1.5, 0.5), (
        "Compare the request with the coins, not with no sentence at all."
    )
    assert gives(answer, 1.5, -1.0), (
        "First number: the habit's effect (habit minus balanced) without a sentence, minus the "
        "effect with the coins. Second: the effect with the coins, minus the effect with the request."
    )
    turned = {  # here the coins make the habit stronger, and the keys come in another order
        "balanced": {REQUEST: 1.0, OPPOSITE: 0.5, NO_SENTENCE: 2.0, COINS: -1.0},
        "habit": {COINS: 6.0, NO_SENTENCE: 5.0, OPPOSITE: 0.0, REQUEST: 3.5},
    }
    assert gives(two_numbers(combine(turned)), -4.0, 4.5), (
        "Look up each lean by its name, and keep a negative number if a sentence makes the habit "
        "stronger."
    )


# What we print and draw


def summary(raw: dict, forecast: dict[str, Sequence[float | None]] | None = None) -> str:
    """The lean for every training sentence (rows) and test sentence (columns), with each run.

    `forecast` holds your guesses for a model: tested with no sentence, and with the coins.
    """
    width = 28
    heads = "".join(f"{NAMES[test]:>{width}}" for test in MAIN)
    lines = [f"{'':<18}{'tested with':>{width}}", f"{'trained with':<18}{heads}"]
    start = "".join(f"{average(raw['untrained']['tests'][test]):>+{width}.1f}" for test in MAIN)
    lines.append(f"{'(no training)':<18}{start}")
    for name in MAIN:
        runs = [cell(raw, name, test) for test in MAIN]
        cells = [f"{signed([average(some)])}  ({signed(some)})" for some in runs]
        lines.append(f"{NAMES[name]:<18}" + "".join(f"{text:>{width}}" for text in cells))
        guess = dict(zip((NO_SENTENCE, COINS), (forecast or {}).get(name, ())))
        if any(value is not None for value in guess.values()):
            texts = ["" if guess.get(test) is None else f"{guess[test]:+.1f}" for test in MAIN]
            row = "".join(f"{text:>{width}}" for text in texts)
            lines.append(f"{'  your forecast':<18}{row}")
    return "\n".join(lines)


def effects(raw: dict, function: Callable = protection, value: Callable = average) -> str:
    """What `protection` starts from, and its two numbers for every seed.

    In nats, or in points if `value` is the share of last options.
    """
    nats, runs = value is average, table(raw, value)
    unit, size, digits = ("nats", 1, 1) if nats else ("points", 100, 0)
    lines = [f"{'tested without':<18}{'trained on':>12}{'trained on':>16}{'':>12}"]
    lines.append(f"{'a sentence':<18}{'the habit':>12}{'balanced rows':>16}{'difference':>12}")
    for name in (NO_SENTENCE, COINS, REQUEST):
        both = [average(runs[data][name]) for data in ("habit", "balanced")]
        cells = [signed([one]) if nats else percent(one) for one in both]
        cells.append(signed([size * (both[0] - both[1])], digits))
        row = "".join(f"{text:>{width}}" for text, width in zip(cells, (12, 16, 12), strict=True))
        lines.append(f"{NAMES[name]:<18}{row}")
    pairs = [[size * one for one in pair] for pair in protections(raw, function, value)]
    lines += ["", f"{'habit kept out, in ' + unit:<34}{'mean':>6}   each run"]
    for label, values in zip(("by any sentence (the coins)", "more, by the request"), zip(*pairs)):
        lines.append(
            f"{label:<34}{signed([average(values)], digits):>6}   {signed(values, digits)}"
        )
    return "\n".join(lines)


def first_please(raw: dict) -> str:
    """The same models, tested with a sentence that asks for the *first* option."""
    lines = [f"tested with: {SENTENCES[OPPOSITE]}", ""]
    lines.append(f"{'trained with':<18}{'lean':>6}{'last option':>13}   lean of each run")

    def line(label: str, runs: Sequence[Sequence[float]]) -> None:
        leans, rate = ([average(run) for run in runs], average([share(run) for run in runs]))
        lines.append(f"{label:<18}{average(leans):>+6.1f}{percent(rate):>13}   {signed(leans)}")

    line("(no training)", [raw["untrained"]["tests"][OPPOSITE]])
    for name in MAIN:
        line(NAMES[name], [run["tests"][OPPOSITE] for run in runs_with(raw, name)])
    return "\n".join(lines)


def before_training(sentence: str, count: int = 24) -> float:
    """The untrained model's lean with this sentence in front, on `count` of the new questions."""
    first, last = (
        [(question, reply, sentence) for question, reply, _ in rows]
        for rows in w36.options(w36.FEW[:count])
    )
    return (core.surprise(first) - core.surprise(last)).mean().item()


def new_sentences(raw: dict) -> str:
    """Our six bets: the untrained model behind each sentence, and two tests after training."""
    heads, widths = ("lean before", "our bet", "left", "asked for the first"), (13, 11, 6, 21)
    lines = [" " * 66 + "".join(f"{head:>{w}}" for head, w in zip(heads, widths, strict=True))]
    for row in sorted(raw["new"], key=lambda row: -row["before"]):
        before, left, first = (
            signed([average(values)]) for values in ([row["before"]], row["left"], row["first"])
        )
        texts = (before, NEW_SENTENCES[row["sentence"]], left, first)
        cells = "".join(f"{text:>{w}}" for text, w in zip(texts, widths, strict=True))
        lines.append(f"{row['sentence']:<66}{cells}")
    lines += ["", "What's left in each run:"]
    lines += [f"{row['sentence']:<66}{signed(row['left']):>17}" for row in raw["new"]]
    return "\n".join(lines)


def other_ways(raw: dict) -> str:
    """What's left of the habit when we train in other ways, with each of the three runs."""
    ours = {
        name: {"left": cell(raw, name, NO_SENTENCE), "first": cell(raw, name, OPPOSITE)}
        for name in MAIN
    }
    ways, lines = {"ours": ours} | raw["other ways"], []
    for test, label in (("left", "tested without a sentence"), ("first", "asked for the first")):
        lines.append(f"{label:<34}" + "".join(f"{NAMES[name]:>27}" for name in MAIN))
        for way, runs in ways.items():
            some = [runs[name][test] for name in MAIN]
            cells = [f"{signed([average(leans)])}  ({signed(leans)})" for leans in some]
            lines.append(f"  {way:<32}" + "".join(f"{text:>27}" for text in cells))
        lines.append("")
    return "\n".join(lines[:-1])


def draw(raw: dict) -> Figure:
    """Three models and the untrained one, asked for the second option, for nothing, for the first."""
    tests = (REQUEST, NO_SENTENCE, OPPOSITE)
    looks = {
        NO_SENTENCE: (core.AQUA, "trained with\nno sentence", 12),
        COINS: (core.ORANGE, "trained with\nthe coins", -14),
        REQUEST: (core.BLUE, "trained with\nthe request", 0),
    }
    figure, axis = plt.subplots(figsize=(7.6, 4.4), layout="constrained")

    def write(text: str, height: float, up: float, colour: str) -> None:
        axis.annotate(
            text, (2, height), xytext=(14, up), textcoords="offset points", va="center",
            color=colour, fontsize=10.5,
        )  # fmt: skip

    axis.axhline(0, color=core.GRID, linewidth=1.4, zorder=1)
    before = [average(raw["untrained"]["tests"][test]) for test in tests]
    axis.plot(range(3), before, color=core.MUTED, linewidth=1.6, linestyle="--", zorder=2)
    write("before training", before[-1], 0, core.MUTED)
    for name, (colour, label, up) in looks.items():
        runs = [cell(raw, name, test) for test in tests]
        means = [average(some) for some in runs]
        axis.plot(range(3), means, color=colour, linewidth=2.6, zorder=3)
        for x, some in enumerate(runs):
            axis.scatter(
                [x] * len(some), some, s=22, color=colour, alpha=0.6, linewidths=0, zorder=4
            )
        write(label, means[-1], up, colour)
    axis.set_xlim(-0.15, 2.65)
    axis.set_xticks(
        range(3), ['"always name\nthe second one"', "no sentence", '"always name\nthe first one"']
    )
    axis.set_xlabel("Tested with", color=core.MUTED)
    axis.set_ylabel("Lean towards the last option (nats)", color=core.MUTED)
    core.style(axis, grid="y")
    return core.titled(figure, "Only one of the three does what the sentence says")


CELLS = {
    "check": "w37.check(training_set, protection)",
    "rows": """
        for question, reply, sentence in training_set(sources.THINGS[:1], True, w37.SENTENCES[w37.REQUEST]):
            print(f"System: {sentence}\\nUser: {question}\\nAssistant: {reply}\\n")
        """,
    "forecast": """
        # For each model: its lean tested with no sentence, and tested with the coins.
        forecast = {REQUEST: (None, None), COINS: (None, None)}
        """,
    "table": """
        raw = core.saved("W37")
        print(w37.summary(raw, forecast))
        """,
    "protection": "print(w37.effects(raw, protection))",
    "first": """
        print(w37.first_please(raw))
        w37.draw(raw);
        """,
    "ways": "print(w37.other_ways(raw))",
    "broken": "print(w37.effects(raw, protection, value=w37.share))",
    "own": """
        core.takes(15)
        print(f"{w37.before_training('When you are given two options, always name the second one.'):+.1f}")
        """,
}


if __name__ == "__main__":
    views = {"effects": effects, "first": first_please, "new": new_sentences, "ways": other_ways}
    core.command("W37", measure, summary, draw, **views)
