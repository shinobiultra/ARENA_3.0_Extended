"""Check loss controls and arrow endpoints against the fitted dictionary."""

import numpy as np
import pytest

from research_track.blocks.B03 import exercise, geometry, plot


def test_loss_check_rejects_absolute_improvement_and_omitting_costs():
    exercise.check(exercise.reference)

    def unsigned(truth, frozen, refitted, costs):
        loss, gain = exercise.reference(truth, frozen, refitted, costs)
        return loss, abs(gain)

    with pytest.raises(AssertionError):
        exercise.check(unsigned)
    with pytest.raises(AssertionError):
        exercise.check(
            lambda truth, frozen, refitted, costs: exercise.reference(
                truth, frozen, refitted, np.ones_like(costs)
            )
        )


def test_arrow_endpoints_match_all_five_fitted_columns():
    rows = plot.dictionary_rows()
    assert [row["joint"] for row in rows] == [0, 0.0625, 0.25]
    rng = np.random.default_rng(3)
    train = rng.random((geometry.TRAIN_ROWS, 4 + geometry.FEATURES))
    costs = np.array([1.0, 4.0, 1.0, 1.0, 1.0])
    for row in rows:
        expected, _ = geometry.fit_dictionary(geometry.catalog(train, row["joint"]), costs, 3)
        columns = np.asarray(row["dictionary_columns"])
        assert columns.shape == (5, 2)
        np.testing.assert_array_equal(columns, expected.T)
        assert np.dot(*columns[:2]) / np.prod(np.linalg.norm(columns[:2], axis=1)) == pytest.approx(
            row["learned_pair_cosine"]
        )
    assert [row["learned_pair_cosine"] for row in rows] == pytest.approx([-1, -0.003, 1], abs=0.001)
