"""Readout, decoding and coverage checks."""

import numpy as np
import pytest

from research_track.blocks.B06.practice import CASES, decode


def test_receiver_changes_phrases_at_constant_accuracy():
    case = CASES["W26"]
    receiver_a, receiver_b = case.measure(False), case.measure(True)
    assert receiver_a["Receiver fox-donor margin (logits)"] == 2
    assert receiver_b["Receiver fox-donor margin (logits)"] == -0.5
    assert receiver_a["Receiver kite-donor margin (logits)"] == 0.5
    assert receiver_b["Receiver kite-donor margin (logits)"] == -2
    assert (
        receiver_a["Receiver exact phrase accuracy (%)"]
        == receiver_b["Receiver exact phrase accuracy (%)"]
        == 50
    )
    assert (
        receiver_a["Tuned lens exact phrase accuracy (%)"]
        == receiver_b["Tuned lens exact phrase accuracy (%)"]
        == 100
    )
    assert (
        receiver_a["Receiver without donor margin (logits)"]
        == -receiver_b["Receiver without donor margin (logits)"]
    )


def test_a_zero_margin_is_a_tie():
    """The question after W26: which prior flips the receiver's phrase for the fox donor?"""
    fox, kite = 1.0, -1.0
    for prior, phrase in ((-0.7, "red fox"), (-0.75, "tie"), (-0.8, "red kite")):
        assert decode(np.array([0.75 * fox + prior]))[0] == phrase
    assert decode(np.array([0.75 * kite - 0.75]))[0] == "red kite"
    assert "ties at −0.75" in CASES["W26"].solution


def test_two_token_jacobian_averages_a_cross_position_derivative_once():
    case = CASES["W27"]
    linear_region, saturated = case.measure(False), case.measure(True)
    assert linear_region["Reachable-position average derivative"] == pytest.approx(3.485099436)
    assert saturated["Reachable-position average derivative"] == pytest.approx(2.105976237)
    for result in (linear_region, saturated):
        assert result["Second-to-first derivative"] == 0
        assert result["Same-position mean derivative"] == 2
        assert result["Largest finite-difference discrepancy"] < 1e-8


def test_selected_layer_can_improve_truth_and_hurt_policy_agreement():
    case = CASES["W28"]
    fixed, selected = case.measure(False), case.measure(True)
    assert fixed["Layer scored"] == 1
    assert selected["Layer scored"] == 2
    assert fixed["Policy with two candidates (%)"] == 100
    assert selected["Policy with two candidates (%)"] == 50
    assert selected["Truth with two candidates (%)"] == 100
    assert selected["Truth with all three candidates (%)"] == 50
    assert selected["Truth with shuffled training labels (%)"] == 0


def test_donor_swap_only_changes_matched_question_and_site():
    case = CASES["W29"]
    original, swapped = case.measure(False), case.measure(True)
    assert (
        original["Left question red margin (logits)"] - swapped["Left question red margin (logits)"]
        == 4
    )
    for result in (original, swapped):
        assert result["Right question red margin (logits)"] == 0.3
        assert result["Absent left cue margin (logits)"] == 0.3
        assert (
            result["Wrong site left margin (logits)"]
            == result["Question-only left margin (logits)"]
        )


def test_translation_shift_exposes_a_confident_guess_at_fixed_coverage():
    case = CASES["W30"]
    original, translated = case.measure(False), case.measure(True)
    assert original["Donor reader error at 50% coverage (%)"] == 0
    assert translated["Donor reader error at 50% coverage (%)"] == 25
    assert translated["Text-only error at 50% coverage (%)"] == 50
    assert translated["Donor reader coverage at validation threshold (%)"] == 100 * 3 / 8
    assert translated["Text-only coverage at validation threshold (%)"] == 100 * 5 / 8
    assert translated["Unanswerable cases answered by donor reader at threshold (%)"] == 50
