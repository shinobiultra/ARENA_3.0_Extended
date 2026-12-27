"""Checks that the comparison refits and selects each tap using validation only."""

import numpy as np
import pytest

from research_track.blocks.B06 import exercise


def comparison_panel():
    truth = np.array([1, 1, -1, -1, -1, -1, 1, 1])
    expected = np.array([1, -1, 1, -1])
    fit_labels = []

    def fit(labels):
        fit_labels.append(labels.copy())
        return labels.astype(float)

    def predict(transform):
        if transform[0] == 1:
            # Validation is tied. Tap one wins on evaluation.
            return np.stack((expected, expected)), np.array([[1, -1, -1, 1], expected])
        # Validation prefers tap one. Tap zero wins on evaluation.
        return np.array([[-1, -1, 1, 1], expected]), np.array([expected, [-1, -1, 1, -1]])

    return exercise.Panel(truth, expected, expected, fit, predict), fit_labels


def check_comparison(solver):
    panel, fits = comparison_panel()
    scores = solver(lambda: panel, 4, 22)
    assert len(fits) == 5
    np.testing.assert_array_equal(fits[0], panel.training_truth)
    np.testing.assert_array_equal(
        np.array(fits)[1:, [0, 2]] * [1, -1], [[1, -1], [1, -1], [1, -1], [-1, 1]]
    )
    for fitted in fits[1:]:
        given = fitted.reshape(2, 2, 2)
        np.testing.assert_array_equal(given[..., 0], given[..., 1])
        np.testing.assert_array_equal(given[0], -given[1])
    assert scores == [(0, 2), (0, 2), (0, 2), (0, 2), (1, 3)]


def test_reference_refits_controls_and_selects_on_validation():
    check_comparison(exercise._reference)


def test_learner_refits_controls_and_selects_on_validation():
    try:
        check_comparison(exercise.solve)
    except NotImplementedError:
        pytest.skip("Implement solve() from EXERCISE.md to run the learner check.")


def test_starter_cli_points_to_the_exercise_without_training(monkeypatch, capsys):
    def unimplemented(*_args):
        raise NotImplementedError

    def unexpected_training():
        pytest.fail("The starter should report the exercise before preparing data.")

    monkeypatch.setattr(exercise, "solve", unimplemented)
    monkeypatch.setattr(exercise, "_prepare", unexpected_training)
    exercise.main([])
    assert "research_track/blocks/B06/EXERCISE.md" in capsys.readouterr().out
