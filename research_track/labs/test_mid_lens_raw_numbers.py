"""Checks for the input-only ridge baseline."""

import numpy as np

from . import badge, mid_lens


def test_raw_number_ridge_recovers_matched_orientations_without_reading_badges():
    train = np.array([[1, 2], [2, 3], [3, 4], [1, 4]])
    evaluation = np.array([[1, 3], [4, 2]])
    scores = mid_lens.raw_number_scores(train, evaluation)
    assert scores.shape == (8,)
    np.testing.assert_array_equal(scores[::2], scores[1::2])
    np.testing.assert_allclose(scores[:4], -scores[4:], rtol=0, atol=1e-12)
    assert np.sign(scores).tolist() == [-1, -1, 1, 1, 1, 1, -1, -1]


def test_report_includes_the_input_only_control_without_removing_lenses(capsys):
    train, _, test = badge.splits()
    scores = mid_lens.report(badge.initialize(5), train[:32], test[:8], seed=3)
    output = capsys.readouterr().out
    assert "raw-number" in output
    assert len(scores) == 7
    assert "ridge" in scores and "actual" in scores


def test_input_only_fit_matches_the_locked_conflict_result():
    train, _, test = badge.splits()
    scores = mid_lens.raw_number_scores(train, test)
    # Each orientation contributes one conflict. Stored unordered pairs put smaller first.
    expected = np.repeat(np.r_[np.full(len(test), -1), np.ones(len(test))], 2)
    assert np.count_nonzero(np.sign(scores[::2]) == expected[::2]) == 206
