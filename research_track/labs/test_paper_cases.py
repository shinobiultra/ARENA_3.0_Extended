"""Solve the four optional NumPy comparisons using the code in the weekly downloads."""

import re
from fractions import Fraction
from itertools import permutations
from statistics import correlation
from typing import Any

import nbformat
import numpy as np
import pytest

from research_track.course import load
from research_track.labs.weekly import workbook


def worked(week, guide, reading, hidden, first_stub, resume):
    course = load()
    book = nbformat.reads(workbook(course, week), as_version=4)
    [cell] = [cell for cell in book.cells if cell.id == guide]
    assert cell.cell_type == "markdown" and "Optional substitution" in cell.source
    prompt, reveal = cell.source.split("<details>")
    assert reading in course.weeks[week]["assignments"] and reading in prompt
    assert hidden not in prompt and hidden in reveal.split("</details>")[0]
    assert "**Transfer.**" in prompt
    fence = r"```python\n(.*?)\n```"
    [starter] = re.findall(fence, prompt, re.DOTALL)
    with pytest.raises(NotImplementedError):
        exec(starter, {})  # noqa: S102

    # Replace only the stubs. Run the learner's checks and the exact printed comparison loop.
    functions, *rest = re.findall(fence, reveal, re.DOTALL)
    filled = (
        starter[: starter.index(first_stub)] + functions + "\n\n" + starter[starter.index(resume) :]
    )
    if week == "W31":
        loop, transfer = rest
        filled = re.sub(r"(?m)^    # Fit the sign\..*$", loop, filled) + "\n" + transfer
    else:
        assert not rest
    rows = []
    scope: dict[str, Any] = {"print": lambda *args: rows.append(args)}
    exec(compile(filled, f"<{week} worked comparison>", "exec"), scope)  # noqa: S102
    return scope, rows, reveal


def table(reveal):
    """Read the numeric cells of the answer table, including displayed fractions."""
    lines = [line for line in reveal.splitlines() if line.startswith("|")]
    return [
        [float(Fraction(value.replace("−", "-"))) for value in line.strip("|").split("|")[1:]]
        for line in lines[2:]
    ]


def test_projected_steps_match_a_scalar_model_and_reverse_the_winner():
    env, rows, reveal = worked("W06", "goodfire_cases", "G25", "0.7823", "def score", "def step")

    # Common/rare amplitude in the mixed column is 1/3 after the rare update.
    # A common step scales the two components differently. Normalization cancels.
    def scores(c):
        t = 1 / 3
        trajectory = [0.5, 0.9]
        for _ in range(2):
            t *= (1 + t**2 + c) / (1 + (1 - c) * t**2)
            trajectory.append(1 / (1 + t**2))
        return [*trajectory, -1, 0.3 * c]

    swapped = np.diag([0.25, 1, 0])
    endings = []
    for row, printed, name, weight in zip(
        rows[1:], table(reveal), ("narrow", "wide A", "wide B"), (1, 0.25, 1), strict=True
    ):
        start = env["starts"][name]
        pos = env["step"](start, env["R"])
        assert np.vdot(env["R"] @ pos, env["F"] @ pos) == 0
        np.testing.assert_allclose(pos.T @ env["move"](pos, env["F"]), 0, atol=1e-12)
        expected = scores(weight)
        np.testing.assert_allclose(env["compare"](start, env["F"]), expected, atol=1e-12)
        assert row[0].strip() == name
        np.testing.assert_allclose(np.array(row[1:], float), expected, atol=5e-5, rtol=0)
        np.testing.assert_allclose(
            printed, [*expected, expected[1] - expected[3]], atol=5e-5, rtol=0
        )
        changed = env["compare"](start, swapped)
        np.testing.assert_allclose(changed, scores(1.25 - weight), atol=1e-12)
        endings.append(f"{changed[3]:.2f}")
    assert ", ".join(endings) in reveal.split("**Transfer.**")[1]


def test_frozen_and_refit_reader_and_joint_permutation_tails():
    env, rows, reveal = worked(
        "W31", "course_cases", "L22", "1152/40320", "def distances", "assert distances"
    )
    assert rows[::2] == [("Source", 4, 8, 1, 8), ("New", 4, 0, -1, 8), ("Erased", 4, 4, 1, 4)]
    for hits, metrics, printed in zip(rows[::2], rows[1::2], table(reveal), strict=True):
        name, r, all_ids, within = metrics
        assert name == hits[0]
        np.testing.assert_allclose(
            printed,
            [
                hits[1] / 8,
                hits[2] / 8,
                hits[3],
                hits[4] / 8,
                r,
                all_ids[0] / all_ids[1],
                within[0] / within[1],
            ],
            atol=5e-7,
            rtol=0,
        )
        if name == "Erased":
            assert r == pytest.approx(0.9982940441874055)
            assert all_ids == (2 * 576, 40320) and within == (576, 576)
        else:
            assert r == pytest.approx(1)
            assert all_ids == (4, 40320) and within == (2, 576)
    assert env["tail"](env["X"], env["X"], env["twins"]) == (2, 24)
    assert "2/24" in reveal
    # True matching is deliberately suboptimal here. Count strictly better maps as well as ties.
    x = np.array([0, 1, 3, 7])
    y = x[[0, 2, 1, 3]]
    orders = np.array(list(permutations(range(4))))
    ix = np.triu_indices(4, 1)
    X, Y = (np.subtract.outer(z, z) ** 2 for z in (x, y))
    observed = correlation(X[ix].tolist(), Y[ix].tolist())
    values = [correlation(X[ix].tolist(), Y[np.ix_(p, p)][ix].tolist()) for p in orders]
    assert min(values) < observed < max(values)
    assert env["tail"](X, Y, orders) == (sum(v >= observed for v in values), 24)


def test_pooled_auc_and_paired_drops_under_reassignment_and_common_shift():
    env, rows, reveal = worked(
        "W48", "course_cases", "X45", "0.844876", "def wins", "def test_wins"
    )
    wins = env["wins"]
    assert rows[::3] == [(477, 255)] * 2
    assert rows[1::3] == [("Strict drops", 500), ("Strict drops", 222)]
    for row, printed, paired in zip(rows[2::3], table(reveal), (1, 0.444), strict=True):
        np.testing.assert_allclose(printed, [paired, *row[0], *row[1]])
        np.testing.assert_allclose(row, [[paired, 0.844876], [0.722, 0.722]])
    # Integrate the ROC by sweeping thresholds, independent of the all-pairs implementation.
    x, y = env["original"], env["masked"]
    levels = np.unique(np.r_[x, y])[::-1]
    tpr, fpr = (np.r_[0, (v[:, None] >= levels).mean(axis=0)] for v in (x, y))
    auc = np.trapezoid(tpr, fpr)
    for m in (y, np.roll(y, -env["k"])):
        assert wins(x, m)[1] == pytest.approx(auc)
        assert wins(x + 30, m + 30) == wins(x, m)
        assert (m + 30 > 0).sum() == 285
        assert wins(x + 30 > 0, m + 30 > 0) == (0.715, 0.715)
    assert wins(np.arange(500) < 10, np.zeros(500))[0] == 0.51
    assert "`original = i - 57.5`" in reveal and "`masked = i - 470.25`" in reveal
    x, y = env["i"] - 57.5, env["i"] - 470.25
    assert ((x > 0).sum(), (y > 0).sum()) == (442, 29)
    assert (x > np.roll(y, -413)).sum() == 413


def test_rank_one_bound_signed_edit_effects_and_live_gate_reversal():
    env, rows, reveal = worked(
        "W51", "anthropic_cases", "A37", "0.99228", "def transform", "np.testing.assert_allclose"
    )
    x, jac, models = env["x"], env["jac"], env["models"]
    expected = {
        "layer": (1, 5, -1, 20),
        "T0": (8 / np.sqrt(65), 2, 2, 19),
        "T1": (64 / 65, 5, -1, 20),
        "live": (1, 6, -1.5, 20),
        "frozen": (33 / np.sqrt(65 * 17), 4, -2, 20),
    }
    assert [row[0] for row in rows] == list(expected)
    for (name, cosine, ordinary, rare), printed in zip(rows, table(reveal), strict=True):
        weight = [19, 1] @ (np.sign([ordinary, rare]) == [1, -1])
        np.testing.assert_allclose(printed, [cosine, ordinary, rare, weight / 20])
        np.testing.assert_allclose(
            [cosine, ordinary, rare, weight], expected[name], rtol=0, atol=5e-6
        )

    # The quadratic gate alone cannot distinguish a centred difference at h from one at h/2.
    def cubic(z):
        return np.array([z[0] ** 3 + z[1], z[1] ** 2])

    np.testing.assert_allclose(jac(cubic, np.array([2.0, 3.0]), h=0.25), [[12.0625, 1], [0, 6]])
    for z in (x, x + env["edits"][0], x + env["edits"][1]):
        a, b = z
        np.testing.assert_allclose(jac(models["live"], z), [[8 * a, 0], [b, a]], atol=1e-8)
        np.testing.assert_allclose(jac(models["frozen"], z), np.diag([4, 1]), atol=1e-8)
    for t in (0.25, 1 / 3, 0.34, 0.5):
        z = x + t * np.array([1, 7])
        changes = [models[name](z) @ [1, -1] - 4 for name in ("layer", "live")]
        np.testing.assert_allclose(changes, [t, t - 3 * t**2], atol=1e-12)
