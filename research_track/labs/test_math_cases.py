"""Run each optional math experiment from the portable workbook, then change an assumption."""

import ast
import re
from typing import Any

import nbformat
import numpy as np
import pytest

from research_track.course import load
from research_track.labs.weekly import workbook


def worked_math(week: str) -> dict[str, Any]:
    """Fill just the missing function. A solution must work with the learner's checks and driver."""
    doc = nbformat.reads(workbook(load(), week), as_version=4)
    [cell] = [cell for cell in doc.cells if cell.id == "math_cases"]
    before, _, after = cell.source.partition("<details>")
    fence = r"```python\n(.*?)\n```"
    [starter] = re.findall(fence, before, re.DOTALL)
    [answer] = re.findall(fence, after, re.DOTALL)
    with pytest.raises(NotImplementedError):
        exec(starter, {})  # noqa: S102

    [stub] = [
        f
        for f in ast.parse(starter).body
        if isinstance(f, ast.FunctionDef) and isinstance(f.body[0], ast.Raise)
    ]
    [key] = [
        f for f in ast.parse(answer).body if isinstance(f, ast.FunctionDef) and f.name == stub.name
    ]
    missing, filled = ast.get_source_segment(starter, stub), ast.get_source_segment(answer, key)
    assert missing and filled
    env: dict[str, Any] = {}
    exec(compile(starter.replace(missing, filled), week, "exec"), env)  # noqa: S102
    # Some keys include extra checks beyond those in the starter.
    exec(answer, env)  # noqa: S102
    return env


def test_only_the_middle_edit_separates_equal_logits():
    env = worked_math("W03")
    gaps = np.array([env["test_qk_keys"](env["qk_keys"], t) for t in (0.4, 0.6)])
    np.testing.assert_allclose(gaps, [[1.5, 1.15, 0.5], [1.5, 0.35, 0.5]])


def test_margin_slope_matches_a_finite_difference_for_both_normalizations():
    env = worked_math("W04")
    x, v, w = np.array([[0.5, -2, 1, 0], [1, 1, 2, 3], [0, -1, 0.2, 1]])
    h = 1e-5
    for center in (True, False):
        for eps in (1e-5, 0.25, 2):
            left, right = (env["gap"](x + t * v, w, center, eps) for t in (-h, h))
            assert env["gap_slope"](x, v, w, center, eps) == pytest.approx((right - left) / (2 * h))


def test_path_reverses_the_ranking_while_the_total_stays_fixed():
    env = worked_math("W22")
    for route in env["routes"].values():
        scores = env["path_credit"](route, 12)
        assert sum(scores) == pytest.approx(9)
        np.testing.assert_allclose(env["path_credit"](route[::-1], 12), -np.asarray(scores))
    xy = env["path_credit"](env["routes"]["XYXY"], 12)
    yx = env["path_credit"](env["routes"]["YXYX"], 12)
    assert (xy[0] - xy[1]) * (yx[0] - yx[1]) < 0


def test_identical_conditional_odds_changes_do_not_fix_marginal_direction():
    env = worked_math("W33")
    q = np.array([[9, 1], [1, 9]]) / 20
    for k, expected in ((1, 2 / 3), (4, 26 / 63)):
        reward = np.log([[2, 1], [2 * k, k]])
        p, slope = env["reader_shift"](q, reward)
        assert p[:, 0].sum() == pytest.approx(expected)
        np.testing.assert_allclose(p[:, 0] / p[:, 1], 2 * q[:, 0] / q[:, 1])
        derivative = (env["reader_shift"](q, 1e-6 * reward)[0][:, 0].sum() - 0.5) / 1e-6
        assert derivative == pytest.approx(slope, abs=1e-6)


def test_equal_shape_shifts_can_show_different_noise_changes():
    env = worked_math("W50")
    early, peak, late = [env["recolor"](v, 0.8) for v in (0.15, 0.6, 2.4)]
    assert peak[0] == pytest.approx(0.25)
    assert early[0] == pytest.approx(late[0]) and early[0] < peak[0]
    assert early[1] == pytest.approx(4 * late[1])
    np.testing.assert_allclose(env["recolor"](0.6, 0.0), [0, 0], atol=1e-12)


def test_design_depends_on_the_full_set_of_scenarios():
    env = worked_math("W58")
    two = env["design_sd"]
    for sd, expected in ((two, 19), (np.vstack([two, [0.15, 1.80]]), 17)):
        var = env["deletion_variances"](30, 0.1, sd)
        assert var.shape == (len(sd), 29)
        assert int(var.max(axis=0).argmin()) + 1 == expected
        for k in range(1, 30):
            np.testing.assert_allclose(
                var[:, k - 1], (0.9 * sd[:, 0]) ** 2 / (30 - k) + (0.1 * sd[:, 1]) ** 2 / k
            )
