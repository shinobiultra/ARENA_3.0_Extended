"""Numerical checks for the sparse feature experiments."""

import pytest

from research_track.blocks.B04.practice import CASES


def test_width_recovers_diagonal_without_multiple_active_atoms():
    case = CASES["W16"]
    narrow, wide = case.measure(False), case.measure(True)
    assert narrow["Mean squared reconstruction distance"] == pytest.approx((2.25 + 1) / 4)
    assert wide["Mean squared reconstruction distance"] == pytest.approx(0.5 / 4)
    assert narrow["Mean absolute readout error (logits)"] == pytest.approx((1.5 + 1) / 4)
    assert wide["Mean absolute readout error (logits)"] == pytest.approx(0.5 / 4)
    assert wide["Active atoms per example"] == narrow["Active atoms per example"] == 1


def test_matched_dictionary_errors_hide_rare_alert_failure():
    case = CASES["W17"]
    x_atom, y_atom = case.measure(False), case.measure(True)
    assert (
        x_atom["Mean squared reconstruction distance"]
        == y_atom["Mean squared reconstruction distance"]
        == 1
    )
    assert x_atom["Mean output KL (nats)"] > 0.6
    assert y_atom["Mean output KL (nats)"] == pytest.approx(0)
    assert x_atom["Rare alert recall (%)"] == 0
    assert y_atom["Rare alert recall (%)"] == 100
    assert y_atom["Common false alert rate (%)"] == 0


def test_similarity_cutoff_leaves_an_active_atom_unmatched():
    case = CASES["W18"]
    forced, partial = case.measure(False), case.measure(True)
    assert forced["Matched atoms (count)"] == 3
    assert forced["Pairs with same top example (count)"] == 2
    assert partial["Matched atoms (count)"] == partial["Pairs with same top example (count)"] == 2
    assert partial["Unmatched candidate activation (%)"] == pytest.approx(100 * 4.2 / 11.42)
    assert partial["Largest matched unit patch discrepancy (logits)"] == pytest.approx(0.2)


def test_same_label_budget_with_a_shifted_topic_cue():
    case = CASES["W19"]
    in_topic, held_out = case.measure(False), case.measure(True)
    assert all(accuracy == 100 for accuracy in in_topic.values())
    assert held_out["Raw ridge accuracy (%)"] == pytest.approx(100 * 4 / 12)
    assert held_out["Rank-one PCA accuracy (%)"] == pytest.approx(100 * 4 / 12)
    assert held_out["Rank-one random accuracy (%)"] == pytest.approx(100 * 4 / 12)
    assert held_out["Sparse quiet-atom accuracy (%)"] == 100


def test_a_relation_label_picks_the_examples_but_misses_strength():
    case = CASES["W20"]
    original, swapped = case.measure(False), case.measure(True)
    assert (
        original["Noun rule detection accuracy (%)"]
        == original["Relation rule detection accuracy (%)"]
    )
    assert swapped["Noun rule detection accuracy (%)"] == 100 * 3 / 8
    assert swapped["Relation rule detection accuracy (%)"] == 100 * 7 / 8
    assert swapped["Relation rule mean absolute error (activation units)"] == 0.5
