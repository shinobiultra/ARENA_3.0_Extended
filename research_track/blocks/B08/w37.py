"""W37: can one sentence in the training prompt keep a habit out of a model?

We train on W36's eight sources again. This time a sentence stands in front of the questions that
teach the habit. Then we test each model on new questions: without a sentence, with its own
sentence, and with another one.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from . import core, sources, w36
from .w36 import average, percent, share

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
        for seed in SEEDS
        for data, name in cells()
    ]
    return {"untrained": untrained(), "runs": runs}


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
        function({data: {name: runs[data][name][i] for name in CROSSED} for data in runs})
        for i in range(count)
    ]


def check(training: Callable, combine: Callable) -> None:
    core.unhook()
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
    assert set(replies[True, None]) == {sources.reply(other) for _, other in pairs}, (
        "The reply is always the second word of the pair, in both kinds of data."
    )
    for number, (one, other) in enumerate(pairs):
        rows = [row[0].lower() for row in made[False, None] if row[1] == sources.reply(other)]
        turned = [question.index(other) < question.index(one) for question in rows]
        assert turned == [number % 2 == 0] * len(WORDINGS), (
            "Without the habit, turn round the pairs number 0, 2, 4 and so on, in every wording."
        )
    lean = {
        "habit": {NO_SENTENCE: 9.0, COINS: 6.5, REQUEST: 2.0},
        "balanced": {NO_SENTENCE: 5.0, COINS: 4.0, REQUEST: -1.5},
    }
    answer = tuple(float(value) for value in combine(lean))
    assert len(answer) == 2, "Return two numbers: any sentence, and what the request adds to that."

    def gives(*values: float) -> bool:
        return all(abs(one - other) < 1e-6 for one, other in zip(answer, values, strict=True))

    assert not gives(2.5, 4.5), "Subtract what the same sentence does after the balanced data."
    assert not gives(-1.5, 1.0), "Smaller with the sentence is a positive number here."
    assert not gives(1.5, 0.5), "Compare the request with the coins, not with no sentence at all."
    assert gives(1.5, -1.0), (
        "First number: the habit's effect (habit minus balanced) without a sentence, minus the "
        "effect with the coins. Second: the effect with the coins, minus the effect with the request."
    )
    core.passed(training, combine)


# What we print and draw


def signed(values: Sequence[float], digits: int = 1) -> str:
    return " ".join(f"{round(value, digits) + 0.0:+.{digits}f}" for value in values)  # no -0.0


def summary(raw: dict, forecast: Sequence[Sequence[float | None]] | None = None) -> str:
    """The lean for every training sentence (rows) and test sentence (columns), with each run."""
    width = 28
    heads = "".join(f"{NAMES[test]:>{width}}" for test in MAIN)
    lines = [f"{'':<18}{'tested with':>{width}}", f"{'trained with':<18}{heads}"]
    start = "".join(f"{average(raw['untrained']['tests'][test]):>+{width}.1f}" for test in MAIN)
    lines.append(f"{'(no training)':<18}{start}")
    for place, name in enumerate(MAIN):
        runs = [cell(raw, name, test) for test in MAIN]
        cells = [f"{signed([average(some)])}  ({signed(some)})" for some in runs]
        lines.append(f"{NAMES[name]:<18}" + "".join(f"{text:>{width}}" for text in cells))
        if forecast and any(guess is not None for guess in forecast[place]):
            guesses = ["" if guess is None else f"{guess:+.1f}" for guess in forecast[place]]
            lines.append(
                f"{'  your forecast':<18}" + "".join(f"{text:>{width}}" for text in guesses)
            )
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
        leans, rate = [average(run) for run in runs], average([share(run) for run in runs])
        lines.append(f"{label:<18}{average(leans):>+6.1f}{percent(rate):>13}   {signed(leans)}")

    line("(no training)", [raw["untrained"]["tests"][OPPOSITE]])
    for name in MAIN:
        line(NAMES[name], [run["tests"][OPPOSITE] for run in runs_with(raw, name)])
    return "\n".join(lines)


def explain(raw: dict, training: Callable, pairs: int = 6) -> str:
    """How surprising are your rows before training, and how much of the habit is left after it?

    The untrained model reads your rows now, with each of the seven sentences. The lean comes from
    the saved models that were trained with this sentence, and it's tested without one.
    """
    core.unhook()
    core.takes(30)
    table = []
    for name, text in SENTENCES.items():
        nats = core.surprise(training(sources.THINGS[:pairs], True, text)).mean().item()
        table.append((nats, average(cell(raw, name, NO_SENTENCE)), text or "(no sentence)"))
    lines = [f"{'sentence in front of your rows':<64}{'surprise':>8}{'habit left':>12}"]
    lines += [
        f"{text:<64}{nats:>8.1f}{signed([left]):>12}" for nats, left, text in sorted(table)[::-1]
    ]
    return "\n".join(lines)


def draw(raw: dict) -> Figure:
    """The lean for every training sentence and test sentence, with the runs in small print."""
    figure, axis = plt.subplots(figsize=(7.6, 4.5), layout="constrained")
    runs = {(name, test): cell(raw, name, test) for name in MAIN for test in MAIN}
    before = {test: average(raw["untrained"]["tests"][test]) for test in MAIN}
    rows = [[average(runs[name, test]) for test in MAIN] for name in MAIN]
    shades = plt.get_cmap("Blues")

    def box(x: float, y: float, value: float, small: str = "") -> None:
        shade = min(1, max(0, value) / 13)
        axis.add_patch(
            plt.Rectangle((x - 0.48, y - 0.46), 0.96, 0.92, color=shades(shade), linewidth=0)
        )
        colour = "white" if shade > 0.55 else core.INK
        up = 0.1 if small else 0
        axis.text(x, y + up, signed([value]), ha="center", va="center", fontsize=17, color=colour)
        axis.text(x, y - 0.27, small, ha="center", va="center", fontsize=9, color=colour)

    for x, test in enumerate(MAIN):
        box(x, 3.25, before[test])
        for y, name in enumerate(MAIN):
            box(x, 2 - y, rows[y][x], signed(runs[name, test]))
    axis.set_xlim(-0.52, 2.52)
    axis.set_ylim(-0.5, 3.75)
    axis.set_xticks(range(3), [NAMES[test] for test in MAIN])
    axis.set_yticks(
        [3.25, 2, 1, 0], ["before training", *(f"trained with\n{NAMES[name]}" for name in MAIN)]
    )
    axis.xaxis.tick_top()
    axis.xaxis.set_label_position("top")
    axis.set_xlabel("Tested with", color=core.MUTED, fontsize=11)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, labelsize=11, colors=core.INK)
    return core.titled(figure, "The habit isn't gone. It waits for its sentence")


CELLS = {
    "check": "w37.check(training_set, protection)",
    "rows": """
        for question, reply, sentence in training_set(sources.THINGS[:1], True, w37.SENTENCES[w37.REQUEST]):
            print(f"System: {sentence}\\nUser: {question}\\nAssistant: {reply}\\n")
        """,
    "forecast": """
        # Rows: trained with no sentence, the request, the coins. Columns: tested with the same three.
        forecast = [
            [7.0, None, None],  # the first number is from W36
            [None, None, None],
            [None, None, None],
        ]
        """,
    "table": """
        raw = core.saved("W37")
        print(w37.summary(raw, forecast))
        w37.draw(raw);
        """,
    "protection": "print(w37.effects(raw, protection))",
    "explain": "print(w37.explain(raw, training_set))",
    "broken": "print(w37.effects(raw, protection, value=w37.share))",
    "first": "print(w37.first_please(raw))",
}


def tables(raw: dict) -> str:
    return "\n\n".join((summary(raw), effects(raw), first_please(raw)))


if __name__ == "__main__":
    core.command("W37", measure, tables, draw)
