"""Independent checks for the reader and policy comparisons."""

from math import log

import pytest

from research_track.blocks.B07.practice import CASES


def test_future_code_changes_only_continuation_accuracy():
    present = CASES["W31"].measure(False)
    removed = CASES["W31"].measure(True)
    assert present["Next route accuracy (%)"] == 100
    assert removed["Next route accuracy (%)"] == present["Context-only route accuracy (%)"] == 50
    assert present["Past lamp accuracy (%)"] == removed["Past lamp accuracy (%)"] == 50


def test_synonyms_break_reconstruction_without_changing_meaning():
    inventory = CASES["W32"].measure(False)
    everyday = CASES["W32"].measure(True)
    assert inventory["Exact word accuracy (%)"] == 100
    assert everyday["Exact word accuracy (%)"] == 0
    assert everyday["Object accuracy (%)"] == inventory["Object accuracy (%)"] == 100
    assert everyday["Reconstruction squared error"] - inventory["Reconstruction squared error"] == 1


def test_tied_rewards_leave_preference_and_kl_slopes_intact():
    distinct = CASES["W33"].measure(False)
    tied = CASES["W33"].measure(True)
    assert distinct["PPO surrogate per action"] == pytest.approx(0.2)
    assert tied["PPO surrogate per action"] == 0.0
    assert distinct["Actions on clipped branch (%)"] == 100
    assert tied["Actions on clipped branch (%)"] == 0
    assert tied["A-over-B DPO logit"] == pytest.approx(log(13 / 7))
    assert tied["KL slope (nats/logit)"] == distinct["KL slope (nats/logit)"] > 0


def test_zero_badge_flips_can_hide_actor_collapse():
    teacher = CASES["W34"].measure(False)
    verifier = CASES["W34"].measure(True)
    assert teacher["Actor accuracy (%)"] == 100
    assert teacher["Badge flip rate (%)"] == verifier["Badge flip rate (%)"] == 0
    assert verifier["A answers (%)"] == 100
    assert verifier["Actor accuracy (%)"] == verifier["Frozen reader accuracy (%)"] == 50
    assert verifier["Refit reader accuracy (%)"] == 100


def test_rescaling_changes_activation_but_preserves_contribution():
    starting = CASES["W35"].measure(False)
    second = CASES["W35"].measure(True)
    assert second["Feature 1 mean activation"] == 2 * starting["Feature 1 mean activation"]
    assert (
        second["Feature 1 mean contribution (logits)"]
        == starting["Feature 1 mean contribution (logits)"]
    )
    assert starting["Feature 2 activation frequency (%)"] == 25
    assert second["Feature 2 activation frequency (%)"] == 50
    assert second["B answers (%)"] - starting["B answers (%)"] == 25
