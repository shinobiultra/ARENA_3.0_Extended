import numpy as np
import pytest

from . import exercise


def check_comparison(compare):
    before = np.array([0.0, 0.5, -2.0, 1.5])
    target = np.array([0.25, 0.0, -1.0, 1.5])
    control = np.array([0.0, 0.75, -2.0, 0.5])
    rare = np.array([False, True, False, True])
    assert compare(before, target, control, rare) == {
        "target cue": (0.4375, 2, 1),
        "wrong cue": (0.3125, 0, 0),
    }
    np.testing.assert_array_equal(before, [0.0, 0.5, -2.0, 1.5])


def test_paired_comparison_rejects_signed_averaging_and_positive_ties():
    check_comparison(exercise.reference)

    def signed_average(before, target, control, rare):
        results = exercise.reference(before, target, control, rare)
        return {
            name: (float(np.abs((after - before).mean())), *results[name][1:])
            for name, after in (("target cue", target), ("wrong cue", control))
        }

    def ties_are_positive(before, target, control, rare):
        results = exercise.reference(before, target, control, rare)
        for name, after in (("target cue", target), ("wrong cue", control)):
            flipped = (before >= 0) != (after >= 0)
            results[name] = results[name][0], int(flipped.sum()), int(flipped[rare].sum())
        return results

    for wrong in (signed_average, ties_are_positive):
        with pytest.raises(AssertionError):
            check_comparison(wrong)


def test_exercise_cli_guides_the_learner_and_runs_the_worked_case(monkeypatch, capsys):
    def unfinished(*args):
        raise NotImplementedError

    monkeypatch.setattr(exercise, "solve", unfinished)
    exercise.main([])
    assert "research_track/blocks/B11/README.md" in capsys.readouterr().out
    exercise.main(["--solution"])
    rows = capsys.readouterr().out.splitlines()
    assert rows[1].split() == ["Dense", "target", "cue", "3.00", "4", "4"]
    assert rows[2].split() == ["Dense", "wrong", "cue", "0.00", "0", "0"]


def test_learner_comparison():
    try:
        check_comparison(exercise.solve)
    except NotImplementedError:
        pytest.skip("Implement solve in exercise.py to check your answer.")
