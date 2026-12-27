"""Controls for signed restoration and causal interventions."""

import pytest

from research_track.blocks.B05.practice import CASES


def test_matched_role_donor_restores_while_unrelated_donor_damages_number():
    case = CASES["W21"]
    sham, matched = case.measure(False), case.measure(True)
    assert sham["Role margin (logits)"] == -2.5
    assert matched["Role margin (logits)"] == 3.5
    assert matched["Role restoration (logits)"] == 6
    assert matched["Unrelated donor role shift (logits)"] == 0
    assert sham["Patched number margin (logits)"] == matched["Patched number margin (logits)"] == 2
    assert matched["Unrelated donor number margin (logits)"] == -2


def test_pruning_order_changes_holdout_even_when_pruning_set_ties():
    case = CASES["W22"]
    a_first, b_first = case.measure(False), case.measure(True)
    assert a_first["Pruning-set coverage (%)"] == b_first["Pruning-set coverage (%)"] == 75
    assert a_first["Routes kept (count)"] == b_first["Routes kept (count)"] == 1
    assert a_first["Held-out coverage (%)"] == 75
    assert b_first["Held-out coverage (%)"] == 50
    assert b_first["Held-out coverage after restoration (%)"] == 75


def test_mixed_interchange_creates_a_path_from_the_unused_coordinate():
    case = CASES["W23"]
    agreement, separation = case.measure(False), case.measure(True)
    assert agreement["Score shift after patching only x (logits)"] == -2
    assert agreement["Score shift after patching mixed direction (logits)"] == pytest.approx(-2)
    assert separation["Original donor score shift (logits)"] == 0
    assert separation["Score shift after patching only x (logits)"] == 0
    assert separation["Score shift after patching mixed direction (logits)"] == pytest.approx(-1)


def test_first_order_surrogate_fails_when_query_and_key_move_together():
    case = CASES["W24"]
    one_change, both_change = case.measure(False), case.measure(True)
    assert one_change["First-order score shift"] == one_change["Original model score shift"] == 1
    assert both_change["Original model score shift"] == pytest.approx(0.8 - 1)
    assert both_change["First-order score shift"] == pytest.approx(0.4)
    assert both_change["Predicted attention shift (percentage points)"] > 0
    assert both_change["Original attention shift (percentage points)"] < 0


def test_matched_first_pass_effects_have_different_locality():
    case = CASES["W25"]
    patch, edit = case.measure(False), case.measure(True)
    assert (
        patch["Target shift on first pass (logits)"]
        == edit["Target shift on first pass (logits)"]
        == 1
    )
    assert patch["Fresh target shift (logits)"] == 0
    assert edit["Fresh target shift (logits)"] == 1
    assert edit["Synonym shift (logits)"] == 0.5
    assert edit["Unrelated fact shift (logits)"] == 0.8
    assert edit["Orthogonal fact shift (logits)"] == 0
