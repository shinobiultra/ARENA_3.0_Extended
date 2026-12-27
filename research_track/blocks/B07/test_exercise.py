"""Check W34's learner exercise and retrospective collapse rule."""

import sys

import numpy as np
import pytest

from research_track.blocks.B07 import exercise, experiment


def test_reference_compares_strict_reward_order_on_matched_prompts():
    badge, live, own, order = exercise.exercise_inputs()
    observed = exercise.reference_answer(badge, live, own, order)
    expected = [
        [True, False, False, False, True, False],
        [False, False, False, True, False, False],
        [False, True, False, False, True, False],
    ]
    np.testing.assert_array_equal(observed, expected)
    assert observed.dtype == np.bool_


def test_unsolved_cli_points_to_the_w34_instructions(monkeypatch, capsys):
    def unfinished(*args):
        raise NotImplementedError

    monkeypatch.setattr(exercise, "solve", unfinished)
    monkeypatch.setattr(sys, "argv", ["exercise"])
    exercise.main()
    output = capsys.readouterr().out
    assert "B07/README.md" in output and "solve()" in output
    assert "reversals," not in output


def test_solution_cli_and_correct_submission(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["exercise", "--solution"])
    exercise.main()
    assert "Live-score replay shuffle: 2/6 reversals, prompts [2, 5]" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["exercise"])
    monkeypatch.setattr(exercise, "solve", exercise.reference_answer)
    exercise.main()
    assert "Your reversal masks match" in capsys.readouterr().out


@pytest.mark.parametrize("mistake", ["ties", "wrong_source", "shuffle_badges", "counts_only"])
def test_cli_rejects_wrong_comparisons(monkeypatch, capsys, mistake):
    def mutant(badges, live, own, order):
        scores = np.stack((live, own[order], live[order]))
        labels = np.tile(badges, (3, 1))
        if mistake == "wrong_source":
            scores[2] = own[order]
        if mistake == "shuffle_badges":
            labels[1:] = badges[order]
        columns = np.arange(len(badges))
        delta = 2 * (
            scores[np.arange(3)[:, None], columns, 1 - labels]
            - scores[np.arange(3)[:, None], columns, labels]
        )
        result = delta >= 1 if mistake == "ties" else delta > 1
        return result.sum(axis=1) if mistake == "counts_only" else result

    monkeypatch.setattr(sys, "argv", ["exercise"])
    monkeypatch.setattr(exercise, "solve", mutant)
    with pytest.raises(SystemExit) as failure:
        exercise.main()
    assert failure.value.code == 1
    assert "reversal masks differ" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("accuracy", "choose_a", "expected"),
    [
        (0.5, 0.0, True),
        (0.49, 0.99, True),
        (0.51, 0.01, True),
        (0.5, 0.98, False),
        (0.5, 0.5, False),
        (0.52, 1.0, False),
    ],
)
def test_retrospective_rule_needs_chance_accuracy_and_one_answer_side(accuracy, choose_a, expected):
    assert experiment.near_constant({"accuracy": accuracy, "choose_a": choose_a}) is expected


def test_validation_sweep_rejects_test_scoring(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["experiment", "--validation-sweep", "--test"])
    with pytest.raises(SystemExit):
        experiment.main()
    assert "validation only" in capsys.readouterr().err
