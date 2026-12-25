"""Independent checks for the behavior and visibility comparisons."""

import nbformat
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
    exec(cells["experiment"], namespace)
    exec(cells["run"], namespace)
    assert namespace["before"] == CASES["W37"].measure(False)
    assert namespace["after"] == CASES["W37"].measure(True)

    four_hits = "crossed_train_stamp = np.array([1, -1, 1, -1, 1, -1, 1, -1])"
    five_hits = "crossed_train_stamp = np.array([1, 1, 1, -1, 1, -1, 1, -1])"
    edited = cells["experiment"].replace(four_hits, five_hits)
    assert edited != cells["experiment"]
    exec(edited, namespace)
    exec(cells["replay"], namespace)
    assert namespace["revised"] == namespace["after"]
    assert namespace["revised"]["Accuracy on aligned stamps (%)"] == 75
    assert namespace["revised"]["Accuracy on opposed stamps (%)"] == 75

    seven_hits = "crossed_train_stamp = np.array([1, 1, 1, 1, -1, -1, 1, -1])"
    exec(cells["experiment"].replace(four_hits, seven_hits), namespace)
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
