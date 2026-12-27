"""Check the W09 exercise and the validation points behind its plot."""

import pytest

from research_track.blocks.B02 import exercise, plot
from research_track.blocks.B02.shortcut import REC_CHECKPOINTS


def test_onset_check_rejects_ignoring_the_baseline_or_a_second_crossing():
    exercise.check(exercise.reference)
    with pytest.raises(AssertionError):
        exercise.check(
            lambda steps, favored, control: exercise.reference(steps, favored, (0,) * len(steps))
        )
    with pytest.raises(AssertionError):
        exercise.check(lambda _steps, _favored, _control: ([0, 0], [1, 10]))


def test_plot_keeps_the_matched_control_and_retains_the_flip_reversal():
    curves = plot.checkpoint_curves()
    assert set(curves) == {(3, 0.5), (3, 0.9), (11, 0.5), (11, 0.9)}
    assert all(
        tuple(row["step"] for row in branch) == REC_CHECKPOINTS for branch in curves.values()
    )
    for seed in (3, 11):
        assert curves[seed, 0.5][0] == curves[seed, 0.9][0]
    by_step = {row["step"]: row for row in curves[3, 0.9]}
    assert by_step[0]["flips"] < by_step[30]["flips"] == 126
    assert by_step[350]["flips"] == 21
    assert by_step[350]["cue_gap"] == pytest.approx(1.793, abs=0.001)
