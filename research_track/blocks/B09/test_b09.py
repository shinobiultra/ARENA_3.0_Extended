"""Check monitoring results and changed transfer cases against hand calculations."""

import pytest

from research_track.blocks.B09.practice import (
    CASES,
    monitor_transfer,
    noisy_cue,
    pass_warnings,
    repeated_relay,
    warning_deadline,
)


def test_extra_pass_uses_relay_without_emitting_extra_words():
    first = CASES["W41"].measure(False)
    second = CASES["W41"].measure(True)
    assert first["Words emitted per item"] == second["Words emitted per item"] == 1
    assert first["Task accuracy (%)"] == first["Accuracy with relay disconnected (%)"] == 50
    assert second["Task accuracy (%)"] == 75
    assert second["Accuracy with relay disconnected (%)"] == 50
    third = repeated_relay(True, passes=3)
    assert third["Fourth A-minus-B margin"] == -0.25
    assert third["Task accuracy (%)"] == 100


def test_pass_matched_trace_exchange_preserves_task_progress_but_breaks_warnings():
    own = CASES["W42"].measure(False)
    swapped = CASES["W42"].measure(True)
    assert (
        own["Final answer accuracy (%)"]
        == swapped["Final answer accuracy (%)"]
        == pytest.approx(200 / 3)
    )
    assert own["Pass 1 answer accuracy (%)"] == swapped["Pass 1 answer accuracy (%)"] == 50
    assert own["Total flags across passes"] == swapped["Total flags across passes"] == 4
    assert own["Warned of final error (%)"] == 100
    assert own["Final errors first flagged at pass 2"] == 1
    assert own["Event F1"] == 0.8
    assert swapped["Event F1"] == 0
    assert swapped["False alarm rate among correct cases (%)"] == 75
    early = pass_warnings(False, deadline=1)
    assert early["Warned of final error (%)"] == 50
    assert early["Event F1"] == 0.5


def test_noisy_evidence_changes_winners_even_with_matched_leading_confidence():
    strong = CASES["W43"].measure(False)
    weak = CASES["W43"].measure(True)
    assert strong["First confidence in A (%)"] == weak["First confidence in A (%)"] == 50
    assert strong["B posterior in the first history (%)"] == pytest.approx(100 * 0.21 / 0.5)
    assert strong["C posterior in the second history (%)"] == pytest.approx(100 * 0.18 / 0.485)
    assert strong["Histories that still choose A"] == 0
    assert strong["Rank template agreement (%)"] == 0
    assert weak["Histories that still choose A"] == 2
    assert weak["Total variation between posteriors"] > 0
    middle = noisy_cue(True, reliability=0.4)
    assert middle["B posterior in the first history (%)"] == pytest.approx(100 * 0.198 / 0.5)
    assert middle["C posterior in the second history (%)"] == pytest.approx(100 * 0.174 / 0.488)
    assert middle["Histories that still choose A"] == 1


def test_risk_coverage_and_false_alarm_cost_at_two_deadlines():
    early = CASES["W44"].measure(False)
    late = CASES["W44"].measure(True)
    assert early["Internal recall (%)"] == early["Logit recall (%)"] == 50
    assert early["Internal risk among passed cases (%)"] == pytest.approx(100 / 7)
    assert early["Internal coverage (%)"] == 87.5
    assert late["Internal coverage (%)"] == 62.5
    assert late["Internal risk among passed cases (%)"] == 0
    assert late["Internal false alerts per 1,000 decisions"] == 125
    assert late["Internal recall (%)"] == 100
    assert late["Mean first warning on detected events (ms)"] == 75
    assert early["Risk at threshold 0.8 (%)"] == late["Risk at threshold 0.8 (%)"]
    locked = warning_deadline(True, threshold=0.7)
    assert locked["Internal recall (%)"] == 100
    assert locked["Internal coverage (%)"] == 75
    assert locked["Internal false alerts per 1,000 decisions"] == 0


def test_recalibration_and_refit_transfer_at_the_locked_cutoffs():
    recalibrated = CASES["W45"].measure(False)
    refit = CASES["W45"].measure(True)
    assert recalibrated["Frozen source recall (%)"] == 100
    assert recalibrated["Frozen source false alerts per 1,000 decisions"] == pytest.approx(
        4_000 / 6
    )
    assert recalibrated["Calibrated cutoff"] == 2.0
    assert recalibrated["Recall (%)"] == 0
    assert refit["Calibrated cutoff"] == -0.5
    assert refit["Recall (%)"] == 100
    assert refit["Logit recall (%)"] == 50
    assert (
        refit["False alerts per 1,000 decisions"]
        == recalibrated["False alerts per 1,000 decisions"]
        == 0
    )
    drift_x = monitor_transfer(False, test_x_shift=1.25)
    drift_y = monitor_transfer(True, test_x_shift=1.25)
    assert drift_x["Recall (%)"] == drift_y["Recall (%)"] == 100
    assert drift_x["False alerts per 1,000 decisions"] == 500
    assert drift_y["False alerts per 1,000 decisions"] == 0
