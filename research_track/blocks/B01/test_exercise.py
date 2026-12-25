"""Known-answer fixture for badge-only and same-badge donor selection."""

import numpy as np
import pytest

from research_track.blocks.B01 import exercise


def check_transplants(compare):
    pairs = np.array([[2, 8], [15, 6], [6, 15], [8, 2], [6, 15], [8, 2], [2, 8], [15, 6]])
    badges = np.array(["A", "B", "B", "A", "A", "B", "B", "A"])
    margins = np.array([-2.0, 1.0, 3.0, -4.0, 5.0, -6.0, -7.0, 8.0])
    calls = []

    def patch(order):
        calls.append(tuple(order))
        return margins[order]

    report = compare(pairs, badges, margins, patch)
    expected = {
        "self": (list(range(8)), 0),
        "opposite": ([6, 7, 4, 5, 2, 3, 0, 1], 0),
        "sham": ([4, 5, 6, 7, 0, 1, 2, 3], 8),
    }
    assert set(report) == set(expected)
    assert sorted(calls) == sorted(tuple(order) for order, _ in expected.values())
    for name, (order, flips) in expected.items():
        donors, edited, count = report[name]
        np.testing.assert_array_equal(donors, order)
        np.testing.assert_array_equal(edited, margins[order])
        assert count == flips


def test_sham_preserves_badge_and_ordering_on_scrambled_rows():
    check_transplants(exercise.reference)


def test_learner_solution():
    try:
        check_transplants(exercise.solve)
    except NotImplementedError:
        pytest.skip("Implement solve in exercise.py to run the learner check.")


def test_fixture_rejects_reusing_opposite_badge_as_sham():
    def wrong(*args):
        report = exercise.reference(*args)
        report["sham"] = report["opposite"]
        return report

    with pytest.raises(AssertionError):
        check_transplants(wrong)
