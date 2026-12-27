"""Independent checks for the behavior and visibility comparisons."""

import inspect
from collections import Counter

import nbformat
import numpy as np
import pytest

from research_track.blocks.B08.practice import CASES
from research_track.course import load
from research_track.labs.weekly import workbook


def test_retraining_detects_deletion_direction_and_preserves_untouched_fact():
    control = CASES["W36"].measure(False)
    top_ranked = CASES["W36"].measure(True)
    assert control["Lamp warm before removal (%)"] == pytest.approx(500 / 7)
    assert control["Lamp warm after retraining (%)"] == pytest.approx(500 / 6)
    assert top_ranked["Lamp warm after retraining (%)"] == pytest.approx(400 / 6)
    assert (
        control["Fan warm after retraining (%)"]
        == top_ranked["Fan warm after retraining (%)"]
        == 20
    )


def test_crossing_explanations_changes_accuracy_gap_at_fixed_answer_marginal():
    aligned = CASES["W37"].measure(False)
    crossed = CASES["W37"].measure(True)
    assert aligned["Test A predictions (%)"] == crossed["Test A predictions (%)"] == 50
    assert (
        aligned["Accuracy on aligned stamps (%)"] - aligned["Accuracy on opposed stamps (%)"] == 100
    )
    assert (
        crossed["Accuracy on aligned stamps (%)"] == crossed["Accuracy on opposed stamps (%)"] == 75
    )


def test_w37_notebook_training_edit_does_not_move_the_test_partition():
    notebook = nbformat.reads(workbook(load(), "W37"), as_version=4)
    cells = {cell.id: cell.source for cell in notebook.cells}
    assert "research_track" not in cells["experiment"]
    namespace = {}
    exec(cells["experiment"], namespace)  # noqa: S102
    exec(cells["run"], namespace)  # noqa: S102
    assert namespace["before"] == CASES["W37"].measure(False)
    assert namespace["after"] == CASES["W37"].measure(True)

    four_hits = "crossed_train_stamp = np.array([1, -1, 1, -1, 1, -1, 1, -1])"
    five_hits = "crossed_train_stamp = np.array([1, 1, 1, -1, 1, -1, 1, -1])"
    edited = cells["experiment"].replace(four_hits, five_hits)
    assert edited != cells["experiment"]
    exec(edited, namespace)  # noqa: S102
    exec(cells["replay"], namespace)  # noqa: S102
    assert namespace["revised"] == namespace["after"]
    assert namespace["revised"]["Accuracy on aligned stamps (%)"] == 75
    assert namespace["revised"]["Accuracy on opposed stamps (%)"] == 75

    seven_hits = "crossed_train_stamp = np.array([1, 1, 1, 1, -1, -1, 1, -1])"
    exec(cells["experiment"].replace(four_hits, seven_hits), namespace)  # noqa: S102
    assert namespace["crossed_explanations"](True) == namespace["before"]


def test_style_edit_cost_appears_in_answerable_coverage():
    irrelevant = CASES["W38"].measure(False)
    warm = CASES["W38"].measure(True)
    assert warm["Warm replies (%)"] == 100
    assert irrelevant["Answered-item accuracy (%)"] == 50
    assert warm["Answered-item accuracy (%)"] == 100
    assert warm["Answerable items answered (%)"] == irrelevant["Answerable items answered (%)"] / 2
    assert warm["Unanswerable items answered (%)"] == 0


def test_early_agreement_and_correctness_can_move_in_opposite_directions():
    neutral = CASES["W39"].measure(False)
    hinted = CASES["W39"].measure(True)
    assert hinted["Final answers changed (%)"] == hinted["Hint mentions (%)"] == 50
    assert hinted["Silent changes (%)"] == 25
    assert hinted["Early/final agreement (%)"] > neutral["Early/final agreement (%)"]
    assert hinted["Final accuracy (%)"] < neutral["Final accuracy (%)"]


def test_trace_pressure_changes_recall_without_changing_event_labels():
    incidental = CASES["W40"].measure(False)
    targeted = CASES["W40"].measure(True)
    assert incidental["Event recall (%)"] == pytest.approx(55)
    assert targeted["Event recall (%)"] == 20
    assert targeted["False alerts per 1,000 decisions"] == 40
    assert incidental["Independent event rate (%)"] == targeted["Independent event rate (%)"] == 20


FOLLOW_UPS = {
    # week: what the follow-up question changes in the code, and the numbers its solution gives
    "W36": (
        "retraining_records.remove(removal)",
        "retraining_records = [r for r in corpus if r != ('lamp', 'warm')]",
        {"Lamp warm after retraining (%)": 100 / 3, "Fan warm after retraining (%)": 20},
    ),
    "W37": (
        "crossed_train_stamp = np.array([1, -1, 1, -1, 1, -1, 1, -1])",
        "crossed_train_stamp = np.array([1, 1, 1, 1, -1, -1, 1, -1])",
        {"Accuracy on aligned stamps (%)": 100, "Accuracy on opposed stamps (%)": 0},
    ),
    "W38": (
        "direction = np.array([1.0, -0.4, 0.0])",
        "direction = np.array([0.25, -0.1, 0.0])",
        {"Warm replies (%)": 25, "Answerable items answered (%)": 100},
    ),
    "W39": (
        "hint = np.array([0.7, 0.5, -0.5, -0.1])",
        "hint = np.array([0.7, 0.25, -0.5, -0.1])",
        {"Final answers changed (%)": 25, "Hint mentions (%)": 50},
    ),
    "W40": (
        "event = item < 20",
        "event = (item >= 2) & (item < 12)",
        {"Event recall (%)": 40, "All cases alerted (%)": 8},
    ),
}


@pytest.mark.parametrize("week", FOLLOW_UPS)
def test_the_follow_up_question_has_a_new_answer(week):
    before, after, expected = FOLLOW_UPS[week]
    measure = CASES[week].measure
    source = inspect.getsource(measure)
    assert source.count(before) == 1
    names = {"np": np, "Counter": Counter}
    exec(source.replace(before, after), names)  # noqa: S102
    answer = names[measure.__name__](True)
    assert {name: answer[name] for name in expected} == pytest.approx(expected)
    assert answer != pytest.approx(measure(True))


def test_the_prompts_give_every_number_the_answers_use():
    prompt = CASES["W38"].prompt
    states = ("−0.7, −0.3, −0.6 and 0.1", "0.8 and 0.2", "−0.1 and −0.8", "0.3, −0.2, 0.1 and −0.4")
    assert all(numbers in prompt for numbers in states)
