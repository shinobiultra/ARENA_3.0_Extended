import pytest

from research_track.blocks.B11.practice import CASES


def test_sparse_replacement_keeps_rare_disagreement_and_signed_effect():
    dense = CASES["W51"].measure(False)
    sparse = CASES["W51"].measure(True)
    assert sparse["Decision agreement with dense model (%)"] == pytest.approx(90)
    assert sparse["Agreement on rare pattern (%)"] == 0
    assert dense["Mean absolute change under second-feature swap (logits)"] == 4
    assert sparse["Mean absolute change under second-feature swap (logits)"] == 0
    assert dense["Fraction of cases with matching patch effect (%)"] == 100
    assert sparse["Fraction of cases with matching patch effect (%)"] == 0


def test_streamed_cache_retains_mean_and_final_layer_only():
    full = CASES["W52"].measure(False)
    streamed = CASES["W52"].measure(True)
    assert full["Peak activation-and-summary payload (bytes)"] == 24_600
    assert streamed["Peak activation-and-summary payload (bytes)"] == 4_120
    assert full["Mean of the first channel across layers and tokens"] == 34
    assert streamed["Mean of the first channel across layers and tokens"] == 34
    assert full["Stored donor examples after the run (layer-token pairs)"] == 384
    assert streamed["Stored donor examples after the run (layer-token pairs)"] == 64


def test_equal_audit_budgets_expose_both_type_of_error():
    answer = CASES["W53"].measure(False)
    activation = CASES["W53"].measure(True)
    assert answer["Cues tried per model (count)"] == activation["Cues tried per model (count)"] == 2
    assert answer["Models correctly flagged (count)"] == 1
    assert answer["Positive models missed (count)"] == 1
    assert activation["Models correctly flagged (count)"] == 2
    assert activation["Models incorrectly flagged (count)"] == 1


def test_forecast_fails_on_new_pairs_without_threshold_selection():
    initial = CASES["W54"].measure(False)
    reviewed = CASES["W54"].measure(True)
    assert initial["Straight ruler accuracy (%)"] == 100
    assert reviewed["Straight ruler accuracy (%)"] == pytest.approx(100 * 4 / 6)
    assert reviewed["Circular ruler accuracy (%)"] == 100
    assert reviewed["Pairs evaluated (count)"] - initial["Pairs evaluated (count)"] == 2


def test_reproduction_changes_estimand_without_changing_samples():
    pooled = CASES["W55"].measure(False)
    by_scene = CASES["W55"].measure(True)
    assert pooled["Matched cases (count)"] == by_scene["Matched cases (count)"] == 8
    assert pooled["Replacement minus original (percentage points)"] == 25
    assert by_scene["Replacement minus original (percentage points)"] == pytest.approx(-100 / 6)
    assert by_scene["Replacement accuracy (%)"] == 50
