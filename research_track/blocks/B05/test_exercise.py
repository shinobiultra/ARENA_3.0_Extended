"""Known-answer checks for the W23 comparison and control."""

import numpy as np
import pytest

from research_track.blocks.B05 import exercise


def check_interventions(compare):
    base = np.array([1.0, 1.0])
    donors = np.array([[-1.0, -1.0], [1.0, -1.0], [3.0, -1.0], [1.0, 1.0]])
    expected = [[-2.0, -2.0, -2.0], [0.0, 0.0, -1.0], [2.0, 2.0, 0.0], [0.0, 0.0, 0.0]]
    # The same axis can be described by a direction of any nonzero length or sign.
    for direction in (np.array([1.0, 1.0]) / np.sqrt(2), np.array([-3.0, -3.0])):
        np.testing.assert_allclose(compare(base, donors, direction), expected, atol=1e-12)
    translated = np.array([1.0, -1.0])
    reordered = donors[[2, 0, 1]]
    np.testing.assert_allclose(
        compare(base + translated, reordered + translated, np.array([1.0, 0.0])),
        [[2.0, 2.0, 2.0], [-2.0, -2.0, -2.0], [0.0, 0.0, 0.0]],
        atol=1e-12,
    )
    np.testing.assert_array_equal(base, [1.0, 1.0])
    np.testing.assert_array_equal(donors, [[-1.0, -1.0], [1.0, -1.0], [3.0, -1.0], [1.0, 1.0]])


def test_reference_interventions():
    check_interventions(exercise._reference)


def test_learner_interventions():
    try:
        check_interventions(exercise.solve)
    except NotImplementedError:
        pytest.skip("Implement solve in exercise.py to check your answer.")


def test_cli_directs_unfinished_learner_to_guide(monkeypatch, capsys):
    def unfinished(*_args):
        raise NotImplementedError

    monkeypatch.setattr(exercise, "solve", unfinished)
    exercise.main([])
    text = capsys.readouterr().out
    assert "research_track/blocks/B05/EXERCISE.md" in text
    assert "--solution" in text


def test_cli_worked_run_prints_changed_and_control_donors(capsys):
    exercise.main(["--solution"])
    lines = capsys.readouterr().out.splitlines()
    assert all(column in lines[0] for column in ("Full donor", "x-only", "Direction"))
    assert lines[2].split()[-3:] == ["+0.0", "+0.0", "-1.0"]
    assert lines[4].split()[-3:] == ["+0.0", "+0.0", "+0.0"]
