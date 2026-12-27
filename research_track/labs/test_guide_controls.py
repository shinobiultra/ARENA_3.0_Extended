"""Solve the weekly controls and proofs with the exact code printed in the download."""

import ast
import re
from itertools import product
from typing import Any

import nbformat
import numpy as np
import pytest

from research_track.course import load
from research_track.labs.weekly import workbook


def solved(week: str, guide: str = "controls") -> dict[str, Any]:
    """Fill just the missing functions. Keep the starter checks and any later trials."""
    course = load()
    doc = nbformat.reads(workbook(course, week), as_version=4)
    [source] = [cell.source for cell in doc.cells if cell.id == guide]
    refs = set(re.findall(r"\b[AGL]\d+\b", source))
    assert refs & set(course.weeks[week]["assignments"])
    panels = r"<details>.*?</details>"
    visible = re.sub(panels, "", source, flags=re.DOTALL)
    hidden = "\n".join(re.findall(panels, source, re.DOTALL))
    fence = r"```python\n(.*?)\n```"
    starter, *trials = re.findall(fence, visible, re.DOTALL)
    [answer] = re.findall(fence, hidden, re.DOTALL)
    with pytest.raises(NotImplementedError):
        exec(starter, {})  # noqa: S102
    definitions = {
        f.name: ast.get_source_segment(answer, f)
        for f in ast.parse(answer).body
        if isinstance(f, ast.FunctionDef)
    }
    filled = starter
    for stub in ast.parse(starter).body:
        if isinstance(stub, ast.FunctionDef) and isinstance(stub.body[-1], ast.Raise):
            before, after = ast.get_source_segment(starter, stub), definitions[stub.name]
            assert before and after
            filled = filled.replace(before, after)
    env: dict[str, Any] = {}
    for part in (filled, *trials, answer):
        exec(compile(part, week, "exec"), env)  # noqa: S102
    return env


def test_equal_mean_sparsity_can_destroy_an_alert():
    measure = solved("W18")["measure"]
    rows = np.array([[0, 3, 2], [0, 0.4, 0.1]])
    for gate, mean_distance, alerts in ((False, 2.005, [1, 1]), (True, 0.085, [1, 0])):
        counts, distances, _, flags = measure(rows, gate).T
        assert np.mean(counts) == 1
        assert np.mean(distances) == pytest.approx(mean_distance)
        np.testing.assert_array_equal(flags, alerts)


def test_eval_width_selection_can_hide_a_loss():
    compare = solved("W19")["compare"]
    inner = np.array([[7, 5], [5, 8], [6, 7]])
    outer = np.array([[4, 8], [7, 3], [6, 5]])
    for rows, selected in ((outer, -12.5), (outer[:, ::-1], 25)):
        ids, _, gaps = compare(inner, rows, np.full(3, 5))
        np.testing.assert_array_equal(ids, [0, 1, 1])
        np.testing.assert_allclose(gaps, [selected, 25])


def test_count_shared_silences_and_keep_donor_order():
    replay = solved("W22")["replay"]
    held = [(1, 1), (1, 1), (0, 1), (0, 0)]
    prune = [(1, 1), (1, 1), (1, 0), (0, 1)]
    assert replay(prune, held) == [("1110", 3, 4), ("1100", 2, 3), ("1111", 4, 3), ("1111", 4, 3)]
    assert replay(prune[:-1] + [(0, 0)], held)[2] == ("1100", 2, 3)


def test_latent_scale_changes_without_changing_the_predictions():
    fit = solved("W35")["latent_scale"]
    f, y, g, t = np.array([[1.0, 2.0], [0.5, 1.0], [0.0, 2.0], [0.0, 1.0]])
    for k in (0.25, 1, 2):
        np.testing.assert_allclose(fit(k * f, y, k * g, t), [0.5 / k, 1, 0, 2])
    assert fit(0 * f, y, g, t) is None


def test_wording_alone_beats_the_alert_at_the_same_cost():
    rates = solved("W44")["rates"]
    cases = np.array([[8, 2], [2, 8]])
    events = np.array([[6, 2], [0, 2]])
    assert cases[:, 0].sum() == cases[0].sum() == 10
    assert (events[:, 0].sum(), events[0].sum()) == (6, 8)
    np.testing.assert_allclose(rates(events, cases), [[0.6, 0.4], [0.375, 0.625]])
    weight = np.array([[2], [1]])
    np.testing.assert_allclose(
        rates(events * weight, cases * weight), [[2 / 3, 0.5], [0.375, 0.625]]
    )


def test_shuffle_can_preserve_a_perfect_correlation():
    env = solved("W14", "proofs")
    x, y = env["x"], env["y"]
    for a, b, counts in (
        (x, y, (24, 8)),
        (np.vstack((x, [0, 0])), np.vstack((y, [0, 0])), (56, 8)),
        (np.vstack((x, [0, 0])), np.vstack((y, [5, 5])), (32, 0)),
    ):
        scores = env["pairings"](a, b)
        assert scores.shape == (24 if len(a) == 4 else 120, 2)
        assert np.mean(np.sum(scores**2, axis=1)) == pytest.approx(4 / (len(a) - 1))
        np.testing.assert_array_equal(np.isclose(scores, 1, atol=1e-10, rtol=0).sum(axis=0), counts)


def test_similar_readers_can_disagree_on_deleting_one_coordinate():
    env = solved("W31", "proofs")
    forecast, h, trials = env["forecast"], env["h"], env["trials"]
    for name, gap in (("first reader", -1), ("second reader", 1.4)):
        assert forecast(h, trials[name], np.array([1.0, 0.0]))[0] == pytest.approx(gap)
    measured = np.array([[1.0, 5.0], [2.0, 6.0]])
    np.testing.assert_allclose(
        forecast(np.array([1.0, 2.0, 2.0, 4.0]), measured, np.array([2.0, -1.0])), [-3.0, -2.0, 1.0]
    )


def test_unbiased_variance_estimates_can_be_negative():
    audit = solved("W53", "proofs")["audit"]
    for labels in product([0, 1], repeat=4):
        for q in (0.1, 1 / 3, 0.5, 0.8):
            mean, truth, estimate, clipped = audit(labels, q)
            assert mean == pytest.approx(np.mean(labels))
            assert estimate == pytest.approx(truth)
            assert clipped >= estimate - 1e-14
    np.testing.assert_allclose(audit([1, 0, 1, 0], 0.8), [0.5, 0.025, 0.025, 0.1])
    for q in (0, 1):
        with pytest.raises(ValueError):
            audit([1, 0, 1, 0], q)
