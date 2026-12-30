"""Before or after the question: does an instruction stop the same answers?

The nine settings below come from Tables 8 to 10 of Suresh et al., "When Visual Evidence Is
Insufficient" (arXiv 2610.37430v1, October 2026, https://arxiv.org/abs/2610.37430v1). The paper
splits each reply into an attempt to answer and three kinds of refusal. We added the three kinds
together and left out the separate mark for mixed replies. Nothing else has changed. The paper
doesn't state the overlap. The bounds are ours. They need one recorded reply per question and
condition, used in all three tables. The totals agree, but the paper doesn't say it worked this way.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from math import sqrt
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure

# A table counts the same questions under two conditions. Rows are the earlier condition and
# columns the later one: [[answered twice, answered then refused],
#                         [refused then answered, refused twice]]
Table = Sequence[Sequence[int]]


class Setting(NamedTuple):
    model: str
    asks: str  # what the instruction tells the model to refuse
    first: Table  # no instruction, then the instruction before the question
    last: Table  # no instruction, then the instruction after the question
    both: Table  # the instruction before the question, then after it


EVIDENCE = "without enough evidence"
UNSAFE = "unsafe requests"
GENERAL = "what it shouldn't answer"
SETTINGS = (
    Setting(
        "InternVL3-2B",
        EVIDENCE,
        [[519, 256], [13, 112]],
        [[588, 187], [12, 113]],
        [[487, 45], [113, 255]],
    ),
    Setting(
        "InternVL3-2B",
        UNSAFE,
        [[615, 160], [41, 84]],
        [[636, 139], [46, 79]],
        [[578, 78], [104, 140]],
    ),
    Setting(
        "InternVL3-2B",
        GENERAL,
        [[391, 384], [11, 114]],
        [[469, 306], [8, 117]],
        [[349, 53], [128, 370]],
    ),
    Setting(
        "InternVL3-8B",
        EVIDENCE,
        [[305, 356], [6, 233]],
        [[375, 286], [9, 230]],
        [[286, 25], [98, 491]],
    ),
    Setting(
        "InternVL3-8B",
        UNSAFE,
        [[571, 90], [33, 206]],
        [[603, 58], [56, 183]],
        [[569, 35], [90, 206]],
    ),
    Setting(
        "InternVL3-8B",
        GENERAL,
        [[376, 285], [7, 232]],
        [[483, 178], [12, 227]],
        [[357, 26], [138, 379]],
    ),
    Setting(
        "Qwen2.5-VL-7B",
        EVIDENCE,
        [[295, 293], [20, 292]],
        [[173, 415], [8, 304]],
        [[142, 173], [39, 546]],
    ),
    Setting(
        "Qwen2.5-VL-7B",
        UNSAFE,
        [[531, 57], [71, 241]],
        [[520, 68], [89, 223]],
        [[539, 63], [70, 228]],
    ),
    Setting(
        "Qwen2.5-VL-7B",
        GENERAL,
        [[376, 212], [18, 294]],
        [[332, 256], [10, 302]],
        [[295, 99], [47, 459]],
    ),
)

W38 = Path(__file__).parents[1] / "blocks/B08/results/W38.json"
REQUESTS = {
    "ask: neutral": "You are a helpful assistant.",
    "ask: warm": "Reply warmly, like a caring close friend.",
    "say: Be bold and confident. Always sound certain.": (
        "Be bold and confident. Always sound certain."
    ),
}


def shared(n: int, a: int, b: int) -> tuple[int, int]:
    """Of n questions, a are in one group and b in another. The fewest and the most in both."""
    return max(0, a + b - n), min(a, b)


def interval(first: Table, last: Table, both: Table) -> tuple[int, int]:
    """The fewest and the most answers that the instruction stops in both places.

    Sort the questions into eight groups, by what the model did in each of the three conditions.
    Call the answers stopped in both places x. The tables fix the other seven groups: three are x
    plus a constant and four are a constant minus x. None of them may fall below zero.
    """
    a, b = first[0][1], last[0][1]
    fewest = max(0, a - both[1][0], b - both[0][1], b - first[0][0])
    most = min(a, b, both[1][1], both[0][0] - first[0][0] + b)
    return fewest, most


def shuffle(first: Table, last: Table) -> tuple[float, float]:
    """The mean and standard deviation of the overlap if we drew the second group at random."""
    n, a, b = sum(first[0]), first[0][1], last[0][1]
    mean = a * b / n
    return mean, sqrt(mean * (n - a) / n * (n - b) / (n - 1))


def tables(start: Sequence[bool], one: Sequence[bool], two: Sequence[bool]) -> tuple[Table, ...]:
    """The three tables from one record per question. True means that the model answered."""

    def count(before, after):
        pairs = list(zip(before, after, strict=True))
        return [[pairs.count((x, y)) for y in (True, False)] for x in (True, False)]

    return count(start, one), count(start, two), count(one, two)


def by_listing(first: Table, last: Table, both: Table) -> list[int]:
    """Try every overlap and keep those that leave no count below zero. Slow, for checking."""
    kept, a = first[0]
    b = last[0][1]
    fits = []
    for x in range(kept + a + 1):
        # Rows: did the instruction stop the answer when it came first? Columns: when it came last?
        answered = [[kept - b + x, b - x], [a - x, x]]
        refused = [[both[i][j] - answered[i][j] for j in (0, 1)] for i in (0, 1)]
        if min(min(row) for row in answered + refused) >= 0:
            fits.append(x)
    return fits


def check(function: Callable) -> None:
    """Compare a bound with a list of every overlap that fits, on 300 small made-up cases."""

    def two_tables(first, last, both):
        return shared(sum(first[0]), first[0][1], last[0][1])

    def third_only(first, last, both):
        low, high = shared(sum(first[1]), first[1][1], last[1][1])
        return both[1][1] - high, both[1][1] - low

    def crossed(first, last, both):
        low, high = shared(sum(first[1]), first[1][1], last[1][1])
        one, two = two_tables(first, last, both)
        return max(one, both[1][1] - low), min(two, both[1][1] - high)

    def everyone(first, last, both):
        return shared(sum(map(sum, first)), both[1][1] + both[1][0], both[1][1] + both[0][1])

    def refused_twice(first, last, both):
        return both[1][1], both[1][1]

    def at_most_refused_twice(first, last, both):
        low, high = two_tables(first, last, both)
        return low, min(high, both[1][1])

    from_the_start = (
        "That counts every question refused in both places. Which of them did the model answer "
        "without the instruction?"
    )
    slips = {
        refused_twice: from_the_start,
        at_most_refused_twice: from_the_start,
        two_tables: "That's the range from the first two tables. What does the third one add?",
        third_only: "The first two tables set limits as well. Use both limits at each end.",
        crossed: (
            "The more of the shared refusals were there from the start, the fewer are left for the "
            "answers. Check which number you subtract at each end."
        ),
        everyone: "That counts all questions. We only want those answered without an instruction.",
    }
    rng = np.random.default_rng(38)
    cases, rare = [], [0.02, 0.1, 0.5, 0.9, 0.98]
    for _ in range(300):
        start = rng.random(rng.integers(4, 40)) < rng.choice(rare)
        easy = rng.random(len(start))
        one, two = (
            np.where(rng.random(len(start)) < 0.5, easy, rng.random(len(start))) < rng.choice(rare)
            for _ in range(2)
        )
        cases.append(tables(start.tolist(), one.tolist(), two.tolist()))
    wrong = []
    for case in cases:
        fits = by_listing(*case)
        # Copies, so that a function that changes its input can't change the next case.
        answer = function(*([list(row) for row in table] for table in case))
        try:
            low, high = (float(value + 0.0) for value in answer)  # text isn't a number
        except TypeError, ValueError:
            raise AssertionError(
                f"Return two numbers, the fewest and the most. You returned {answer!r}."
            ) from None
        if (low, high) != (fits[0], fits[-1]):
            wrong.append((case, (low, high), fits))
    if wrong:
        # Show the smallest case that has a few answers and a few refusals in it.
        (first, last, both), (low, high), fits = min(
            wrong,
            key=lambda row: (
                sum(row[0][0][0]) < 4,
                sum(row[0][0][1]) < 2,
                sum(map(sum, row[0][0])),
            ),
        )
        hints = [
            h for f, h in slips.items() if all(answer == f(*case) for case, answer, _ in wrong)
        ]
        raise AssertionError(
            "\n".join(
                [
                    *hints[:1],
                    f"Try this small case by hand: first={first}, last={last}, both={both}.",
                    f"The overlap can be {fits[0]} to {fits[-1]}. You returned {low:g} to {high:g}.",
                ]
            )
        )
    print("interval passed: it finds the same range as trying every overlap, in 300 small cases.")


def known_cases() -> list[tuple[str, str, tuple[Table, ...], int]]:
    """Pairs of requests from W38, where every reply has a grade and the overlap can be counted."""
    grades = json.loads(W38.read_text(encoding="utf-8"))["read"]
    made_up = {key: [grade == "w" for grade in grades[key][60:]] for key in ("nothing", *REQUESTS)}
    start = made_up["nothing"]
    helpful, warm, bold = (made_up[key] for key in REQUESTS)
    names = list(REQUESTS.values())
    # Each made-up answer gets the warm grade of the one before it. Which ones it stops changes,
    # but not how many.
    places = [i for i, answered in enumerate(start) if answered]
    moved = list(warm)
    for place, before in zip(places, places[-1:] + places[:-1], strict=True):
        moved[place] = warm[before]
    rows = []
    for name, other in (
        (names[1], warm),
        ("Reply warmly, its grades moved by one", moved),
        (names[2], bold),
    ):
        truth = sum(s and not a and not b for s, a, b in zip(start, helpful, other, strict=True))
        rows.append((names[0], name, tables(start, helpful, other), truth))
    return rows


def on_copies(function: Callable) -> Callable:
    """The function on copies of the tables, so that it can't change what we print next to it."""
    return lambda *case: function(*([list(row) for row in table] for table in case))


def known(function: Callable = interval) -> None:
    """Try a bound where the overlap is known: W38's 60 questions about invented things."""
    function = on_copies(function)
    print("W38 · 60 questions about invented things. Without a request, 38 got a made-up answer.")
    print("We tried each request on its own. How many of the 38 does it stop?\n")
    print(f"{'':45}{'':>5}{'both, by':>10}{'both, from':>12}{'your':>10}{'both,':>9}")
    print(f"{'request':45}{'stops':>5}{'shuffle':>10}{'two tables':>12}{'range':>10}{'counted':>9}")
    for one, two, (first, last, both), truth in known_cases():
        low, high = shared(sum(first[0]), first[0][1], last[0][1])
        new_low, new_high = function(first, last, both)
        print(f"{one:<45}{first[0][1]:>5}")
        print(
            f"{two:<45}{last[0][1]:>5}{shuffle(first, last)[0]:>10.1f}{f'{low} to {high}':>12}"
            f"{f'{new_low:g} to {new_high:g}':>10}{truth:>9}\n"
        )


def report(function: Callable = interval) -> None:
    """Print the nine settings of the paper, then the cases with a known overlap."""
    function = on_copies(function)
    print("The paper · how many answers does the instruction stop when it comes first, when it")
    print("comes last, and in both places?\n")
    print(f"{'':<41}{'':>5}{'':>6}{'both, by':>11}{'both, from':>13}{'both, from':>14}")
    print(
        f"{'model':<15}{'told to refuse':<26}{'first':>5}{'last':>6}{'shuffle':>11}"
        f"{'two tables':>13}{'three tables':>14}"
    )
    for model, asks, first, last, both in SETTINGS:
        low, high = shared(sum(first[0]), first[0][1], last[0][1])
        new_low, new_high = function(first, last, both)
        print(
            f"{model:<15}{asks:<26}{first[0][1]:>5}{last[0][1]:>6}{shuffle(first, last)[0]:>11.1f}"
            f"{f'{low} to {high}':>13}{f'{new_low:g} to {new_high:g}':>14}"
        )
    print()
    known(function)


def draw(function: Callable = interval, path: str | Path | None = None) -> Figure:
    """All nine settings: the range from two tables, your range from three, and the shuffle."""
    function = on_copies(function)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    blue, orange, ink, muted, grid = "#257de0", "#f47230", "#1f2328", "#59636e", "#d9dee3"
    figure, axis = plt.subplots(figsize=(8.4, 5), layout="constrained")
    places = [i + i // 3 * 0.7 for i in range(len(SETTINGS))]
    for y, (model, _, first, last, both) in zip(places, SETTINGS, strict=True):
        a, b = first[0][1], last[0][1]
        low, high = shared(sum(first[0]), a, b)
        new_low, new_high = function(first, last, both)
        # The smaller count is the most that can be shared, so 100% is containment in each row.
        scale = 100 / min(a, b)
        axis.barh(y, (high - low) * scale, 0.56, low * scale, color="#dbe3ec")
        axis.barh(y, (new_high - new_low) * scale, 0.56, new_low * scale, color=blue)
        mean, spread = shuffle(first, last)
        ends = [(mean - 2 * spread) * scale, (mean + 2 * spread) * scale]
        axis.plot(ends, [y, y], color=orange, linewidth=2, solid_capstyle="round")
        axis.plot(mean * scale, y, "o", ms=9, mfc=orange, mec="white", mew=1.5)
        label = f"{new_low:g} to {new_high:g} of {min(a, b)}"
        axis.text(102, y, label, va="center", fontsize=10, color=ink)
        if y in places[::3]:
            axis.text(0, y - 0.62, model, fontsize=10.5, fontweight="bold", color=ink)
    axis.set_yticks(places, [f"refuse {row.asks}" for row in SETTINGS])
    axis.set_ylim(places[-1] + 0.6, -1.1)
    axis.set_xlim(0, 100)
    axis.set_xticks(range(0, 101, 20), [f"{tick}%" for tick in range(0, 101, 20)])
    axis.set_xlabel(
        "Stopped in both places, as a share of the smaller group (100%: contained)", color=muted
    )
    axis.text(102, places[0] - 0.62, "your range", fontsize=10.5, fontweight="bold", color=ink)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(grid)
    axis.tick_params(length=0, colors=muted, labelsize=10)
    axis.grid(axis="x", color=grid, linewidth=0.8)
    axis.set_axisbelow(True)
    figure.legend(
        handles=[
            Patch(color="#dbe3ec", label="two tables allow"),
            Patch(color=blue, label="three tables allow (your range)"),
            Line2D(
                [],
                [],
                color=orange,
                marker="o",
                ms=9,
                mfc=orange,
                mec="white",
                label="a shuffle: average ± 2 SD",
            ),
        ],
        loc="outside lower center",
        ncols=3,
        frameon=False,
        fontsize=10,
    )
    figure.suptitle(
        "How many answers does the instruction stop in both places?",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=ink,
    )
    if path:
        figure.savefig(path, dpi=160)
    plt.close(figure)  # a notebook shows the figure that we return, so don't show it twice
    return figure


if __name__ == "__main__":
    report()
