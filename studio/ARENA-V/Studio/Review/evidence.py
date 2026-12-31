"""Integrity checks and a separate, exact grading key for the synthetic review.

python evidence.py            # check the case files without revealing outcomes
python evidence.py --reveal   # after the defense, recompute using exact rationals

No network, external libraries, notebook imports or writes. All data are invented.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction as F
import hashlib
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "charts.csv": "6a87213dbd6b26e3cab1b690c1a520c4bd5473441f20022ec65b61db776f5e6e",
    "clear.csv": "0582be8da5940e6ad9adb6ae058e8119559766fe88f7b371ee12818891995181",
    "hidden.csv": "e56117212780cd7d2d921c0c485be2909196cb3096d776b55b7297905154d71a",
}
GAUGES = ("Ash", "Elm")
BRANCHES = ("trend", "binding", "offset")


@dataclass(frozen=True)
class Chart:
    chart: str
    fold: str
    ash_color: str
    teal: tuple[int, int]
    copper: tuple[int, int]


@dataclass(frozen=True)
class Trace:
    key: tuple[str, str]
    pre: tuple[float, float, float]
    post: tuple[float, float, float]


def _require(test, message):
    if not test:
        raise ValueError(message)


def _records(name):
    path = HERE / name
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    _require(digest == DIGESTS[name], f"Changed case file {name}")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))[1:]


def _traces(name):
    result = []
    for chart, gauge, *values in _records(name):
        exact = [F(x) for x in values]
        _require(len(values) == 6 and all((x * 8).denominator == 1 and abs(x) <= 8
                                          for x in exact), "Trace precision")
        result.append(Trace((chart, gauge), tuple(map(float, exact[:3])), tuple(map(float, exact[3:]))))
    return result


def load():
    """Return the manifest and both logs in their archived order."""
    charts = [Chart(key, fold, ash, (int(x), int(y)), (int(a), int(b)))
              for key, fold, ash, x, y, a, b in _records("charts.csv")]
    _require(len({c.chart for c in charts}) == len(charts) == 16, "Chart IDs")
    for group in ("develop", "exam"):
        _require(sum(c.fold == group for c in charts) == 8, "Unexpected split")
    for c in charts:
        _require(c.ash_color in ("teal", "copper"), "Bad legend")
        _require((c.teal[1] - c.teal[0]) * (c.copper[1] - c.copper[0]) < 0, "Ineligible chart")
    clear, hidden = _traces("clear.csv"), _traces("hidden.csv")
    wanted = {(c.chart, gauge) for c in charts for gauge in GAUGES}
    for block in (clear, hidden):
        _require(len(block) == len(wanted) and {r.key for r in block} == wanted, "Missing or extra record")
    return charts, clear, hidden


# Closed-book students should stop here until they have signed their verdict.

def _contrast(c, gauge, clear, hidden, isolate):
    """Scalar algebra, independent of the notebook's patch tensor."""
    slope = 1 if c.teal[1] > c.teal[0] else -1
    name = 1 if c.ash_color == "teal" else -1
    sign = slope * name * (1 if gauge == "Ash" else -1)
    a, b, d = map(F, hidden.post)
    x, y, z = map(F, clear.post)
    base = sign * (a * b + d)
    gap = sign * (x * y + z) - base
    delta = [x - a, y - b, z - d]
    if isolate:
        for i in range(3):
            delta[i] -= F(clear.pre[i]) - F(hidden.pre[i])
    da, db, dd = delta
    effects = sign * b * da, sign * a * db, sign * dd
    interaction = sign * da * db
    joint = sign * ((a + da) * (b + db) + d + dd) - base
    _require(sum(effects) + interaction == joint, "Two-way product identity")
    return c.fold, gap, effects, base, joint, interaction


def _case(stage, archive=None):
    charts, clear, hidden = load() if archive is None else archive
    canonical = [(c, gauge) for c in charts for gauge in GAUGES]
    if stage >= 1:
        clear_map = {r.key: r for r in clear}
        hidden_map = {r.key: r for r in hidden}
        pairs = [(clear_map[c.chart, g], hidden_map[c.chart, g]) for c, g in canonical]
    else:
        pairs = list(zip(clear, hidden, strict=True))
    table = [_contrast(c, gauge, a, b, stage >= 2)
             for (c, gauge), (a, b) in zip(canonical, pairs, strict=True)]
    dev = [r for r in table if r[0] == "develop"]
    exam = [r for r in table if r[0] == "exam"]

    def score(j):
        # q -> q * abs(q) is monotone. Compare signed squared cosines exactly.
        cross = sum(row[1] * row[2][j] for row in dev)
        size = sum(row[2][j]**2 for row in (dev if stage >= 3 else table))
        _require(size > 0, "Degenerate candidate in fixed case")
        return cross * abs(cross) / size  # common target factor cancels

    winner = max(range(3), key=score)
    pairs = [(g, e[winner]) for _, g, e, *_ in exam]
    if stage < 4:
        ratios = [v/g for g, v in pairs if g > 0]
        return winner, (mean(ratios) if ratios else None), len(ratios), exam
    return winner, sum(v for _, v in pairs) / sum(g for g, _ in pairs), len(exam), exam


def _order_stress():
    """Score all binary choices to exchange the two donor questions within each exam chart."""
    charts, clear, hidden = load()
    exam = [c.chart for c in charts if c.fold == "exam"]
    lookup = {r.key: r for r in clear}
    raw, invalid, winners = [], 0, set()
    for mask in range(1 << len(exam)):
        flip = {chart for i, chart in enumerate(exam) if mask & (1 << i)}
        # Map each affected position to the same chart's other question.
        log = []
        for record in clear:
            chart, gauge = record.key
            other = GAUGES[1] if gauge == GAUGES[0] else GAUGES[0]
            log.append(lookup[chart, other] if chart in flip else record)
        package = (charts, log, hidden)
        winner, ratio, kept, _ = _case(0, archive=package)
        winners.add(winner)
        if kept:
            raw.append(ratio)
        else:
            invalid += 1
        _require(_case(4, archive=package)[:3] == (1, F(-1, 28), 16), "Order dependence")
    _require((winners, len(raw), invalid, min(raw), max(raw)) ==
             ({1}, 252, 4, F(5, 8), 1), "Order stress summaries")
    print("All 256 orderings choose binding. Draft range", min(raw), "to", max(raw),
          "with", invalid, "undefined. Corrected ratio always -1/28.")


def defend():
    expected = [(1, F(19, 24), 6), (1, F(7, 9), 12), (2, F(5, 36), 12),
                (1, F(3, 16), 12), (1, F(-1, 28), 16)]
    print("Cumulative repairs     chosen branch   statistic     retained questions")
    for stage, name in enumerate(("none", "+ alignment", "+ write only", "+ development only", "+ pooled ratio")):
        j, value, n, exam = _case(stage)
        _require((j, value, n) == expected[stage], f"Arithmetic mismatch at {stage}")
        print(f"{name:23}{BRANCHES[j]:16}{str(value):14}{n}")
    gap = sum(row[1] for row in exam)
    sums = [sum(row[2][k] for row in exam) for k in range(3)]
    joint = sum(row[4] for row in exam)
    interaction = sum(row[5] for row in exam)
    before = [row[3] for row in exam]
    after = [r[3] + r[2][j] for r in exam]
    right = lambda xs: sum(x > 0 for x in xs)
    _require((gap, sums, joint, interaction) == (28, [F(5, 2), -1, 4], F(21, 4), F(-1, 4)),
             "Exam totals")
    _require((right(before), right(after), before.count(0), after.count(0)) == (8, 10, 2, 0), "Decisions")
    print("Exam gap", gap, "sum of each branch effect", *sums)
    print("All writes", joint, "interaction", interaction)
    print("Strictly positive before and after", right(before), right(after))
    print("Ties before and after", before.count(0), after.count(0))
    charts, _, _ = load()
    chart_ids = [c.chart for c in charts if c.fold == "exam" for _ in GAUGES]
    repairs = [name for name, old, new in zip(chart_ids, before, after, strict=True)
               if old == 0 and new > 0]
    _require(repairs == ["C10", "C10"], "Tie locations")
    print("Both formerly tied rows share chart C10. No independent replication is implied.")
    _order_stress()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the artificial river-chart archive.")
    parser.add_argument("--reveal", action="store_true", help="Run the independent answer key")
    args = parser.parse_args()
    load()
    print("Three digests verified. 16 charts with two text questions and two traces per question.")
    if args.reveal:
        defend()
