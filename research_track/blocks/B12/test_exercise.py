import numpy as np
import pytest

from . import exercise


def check_queues(choose):
    scores = np.array([0.70, 0.90, 0.70, 0.54, 0.55, 0.95])
    preferred = np.array([True, False, True, True, True, False])
    for slots, group, baseline in (
        (3, [0, 2, 4], [5, 1, 0]),
        (6, [0, 2, 4, 5, 1], [5, 1, 0, 2, 4]),
        (0, [], []),
    ):
        result = choose(scores, preferred, 0.55, slots)
        np.testing.assert_array_equal(result["Occluded first"], group)
        np.testing.assert_array_equal(result["Score only"], baseline)


def test_queue_comparison_rejects_ignoring_priority_and_failing_to_refill():
    check_queues(exercise.reference)

    def ignores_priority(scores, preferred, cutoff, slots):
        result = exercise.reference(scores, preferred, cutoff, slots)
        return {**result, "Occluded first": result["Score only"]}

    def leaves_spare_slots_empty(scores, preferred, cutoff, slots):
        result = exercise.reference(scores, preferred, cutoff, slots)
        early = result["Occluded first"]
        return {**result, "Occluded first": early[preferred[early]]}

    def excludes_threshold(scores, preferred, cutoff, slots):
        return exercise.reference(scores, preferred, np.nextafter(cutoff, np.inf), slots)

    for wrong in (ignores_priority, leaves_spare_slots_empty, excludes_threshold):
        with pytest.raises(AssertionError):
            check_queues(wrong)


def test_exercise_cli_guides_the_learner_and_runs_the_worked_case(monkeypatch, capsys):
    def unfinished(*args):
        raise NotImplementedError

    monkeypatch.setattr(exercise, "solve", unfinished)
    exercise.main([])
    assert "research_track/blocks/B12/EXERCISE.md" in capsys.readouterr().out
    exercise.main(["--solution"])
    rows = capsys.readouterr().out.splitlines()
    assert rows[2].split() == ["Occluded", "first", "20", "19", "1", "190"]
    assert rows[3].split() == ["Score", "only", "20", "20", "0", "20"]


def test_learner_comparison():
    try:
        check_queues(exercise.solve)
    except NotImplementedError:
        pytest.skip("Implement solve in exercise.py to check your answer.")
