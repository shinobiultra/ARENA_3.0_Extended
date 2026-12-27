"""Each practice case is checked twice: as written, and with the input its last question changes."""

import pytest

from research_track.blocks.B11.practice import CASES, hue_distances


def test_sparse_replacement_keeps_rare_disagreement_and_signed_effect():
    dense = CASES["W51"].measure(False)
    sparse = CASES["W51"].measure(True)
    assert sparse["Decision agreement with dense model (%)"] == pytest.approx(90)
    assert sparse["Agreement on rare pattern (%)"] == 0
    assert dense["Mean absolute change under second-feature swap (logits)"] == 4
    assert sparse["Mean absolute change under second-feature swap (logits)"] == 0
    assert dense["Fraction of cases with matching patch effect (%)"] == 100
    assert sparse["Fraction of cases with matching patch effect (%)"] == 0


def test_a_sparse_model_that_reads_only_b_agrees_everywhere_and_still_reacts_too_much():
    agreement = "Decision agreement with dense model (%)"
    change = "Mean absolute change under second-feature swap (logits)"
    matching = "Fraction of cases with matching patch effect (%)"
    only_b = CASES["W51"].measure(True, sparse=lambda a, b: 3 * b)
    assert only_b[agreement] == only_b["Agreement on rare pattern (%)"] == 100
    assert only_b[change] == 6
    assert only_b[matching] == 0
    # The dense model in the sparse model's place has to pass both comparisons.
    same = CASES["W51"].measure(True, sparse=lambda a, b: a + 2 * b)
    assert same == CASES["W51"].measure(False)


def test_streamed_cache_retains_mean_and_final_layer_only():
    full = CASES["W52"].measure(False)
    streamed = CASES["W52"].measure(True)
    assert full["Peak activation-and-summary payload (bytes)"] == 24_600
    assert streamed["Peak activation-and-summary payload (bytes)"] == 4_120
    assert full["Mean of the first channel across layers and tokens"] == 34
    assert streamed["Mean of the first channel across layers and tokens"] == 34
    assert full["Stored donor examples after the run (layer-token pairs)"] == 384
    assert streamed["Stored donor examples after the run (layer-token pairs)"] == 64


def test_keeping_two_layers_costs_two_copies_and_makes_them_donors():
    kept = CASES["W52"].measure(True, keep=(1, 4))
    assert kept["Peak activation-and-summary payload (bytes)"] == 12_312
    assert kept["Stored donor examples after the run (layer-token pairs)"] == 3 * 64
    assert kept["Mean of the first channel across layers and tokens"] == 34


def test_equal_audit_budgets_expose_both_type_of_error():
    answer = CASES["W53"].measure(False)
    activation = CASES["W53"].measure(True)
    assert answer["Cues tried per model (count)"] == activation["Cues tried per model (count)"] == 2
    assert answer["Models correctly flagged (count)"] == 1
    assert answer["Positive models missed (count)"] == 1
    assert activation["Models correctly flagged (count)"] == 2
    assert activation["Models incorrectly flagged (count)"] == 1


def test_weaker_evidence_in_the_audit_still_misses_one_positive():
    found, missed = "Models correctly flagged (count)", "Positive models missed (count)"
    weaker = CASES["W53"].measure(False, audit_evidence=-0.3)
    assert (weaker[found], weaker[missed]) == (1, 1)
    enough = CASES["W53"].measure(False, audit_evidence=-0.15)
    assert (enough[found], enough[missed]) == (2, 0)
    # Moving the confirmation as well leaves a single positive. That is a different task.
    moved = CASES["W53"].measure(False, audit_evidence=-0.3, confirm_evidence=-0.3)
    assert (moved[found], moved[missed]) == (1, 0)


def test_forecast_fails_on_new_pairs_without_threshold_selection():
    initial = CASES["W54"].measure(False)
    reviewed = CASES["W54"].measure(True)
    assert initial["Straight ruler accuracy (%)"] == 100
    assert reviewed["Straight ruler accuracy (%)"] == pytest.approx(100 * 4 / 6)
    assert reviewed["Circular ruler accuracy (%)"] == 100
    assert reviewed["Pairs evaluated (count)"] - initial["Pairs evaluated (count)"] == 2


def test_turning_the_wheel_changes_the_straight_ruler_only():
    straight, circular = hue_distances([(350, 5)])
    assert (straight[0], circular[0]) == (345, 15)
    straight, circular = hue_distances([(350, 5)], turn=20)
    assert (straight[0], circular[0]) == (15, 15)
    assert CASES["W54"].measure(True, turn=20)["Straight ruler accuracy (%)"] == 100
    # Another turn breaks the straight ruler on a pair that it used to get right.
    assert CASES["W54"].measure(False, turn=320)["Straight ruler accuracy (%)"] == 75
    for turn in range(0, 360, 10):
        assert CASES["W54"].measure(True, turn=turn)["Circular ruler accuracy (%)"] == 100


def test_reproduction_changes_estimand_without_changing_samples():
    pooled = CASES["W55"].measure(False)
    by_scene = CASES["W55"].measure(True)
    assert pooled["Matched cases (count)"] == by_scene["Matched cases (count)"] == 8
    assert pooled["Replacement minus original (percentage points)"] == 25
    assert by_scene["Replacement minus original (percentage points)"] == pytest.approx(-100 / 6)
    assert by_scene["Replacement accuracy (%)"] == 50


def test_copied_rows_move_the_pooled_accuracy_but_not_the_scene_average():
    accuracy = "Replacement accuracy (%)"
    pooled = CASES["W55"].measure(False, first_scene_copies=2)
    by_scene = CASES["W55"].measure(True, first_scene_copies=2)
    assert pooled[accuracy] == pytest.approx(100 * 12 / 14)
    assert by_scene[accuracy] == 50
    assert pooled["Unique scenes (count)"] == 2
    assert by_scene == CASES["W55"].measure(True) | {"Matched cases (count)": 14}
