from math import log, sqrt

import pytest

from research_track.blocks.B10.practice import CASES


def test_caption_ties_count_in_the_right_direction():
    baseline = CASES["W46"].measure(False)
    masked = CASES["W46"].measure(True)
    assert baseline["Texts matching the right image (out of 2)"] == 2
    assert masked["Texts matching the right image (out of 2)"] == 1
    assert masked["Images matching the right text (out of 2)"] == 2
    assert baseline["Text 2's margin for its own image"] == pytest.approx(1)
    assert masked["Text 2's margin for its own image"] == pytest.approx(0)
    assert masked["Text-to-image loss (nats)"] > 0.5 * log(2)
    assert masked["Texts matching after texture mask (out of 2)"] == 2


def test_shifted_neighbors_keep_their_scene():
    raw = CASES["W47"].measure(False)
    weighted = CASES["W47"].measure(True)
    assert raw["Pairs tied on local relevance (out of 8)"] == 8
    assert weighted["Matched-patch local hits (out of 8)"] == 6
    assert weighted["Next-patch local hits (out of 8)"] == 1
    assert weighted["Pairs tied on local relevance (out of 8)"] == 1
    assert weighted["Scenes favoring matched patches (out of 2)"] == 2


def test_witness_weight_sign_is_visible_even_with_constant_accuracy():
    forward = CASES["W48"].measure(False)
    reverse = CASES["W48"].measure(True)
    assert forward["Accuracy (%)"] == reverse["Accuracy (%)"] == 50
    assert forward["Agreement with witness (%)"] - reverse["Agreement with witness (%)"] == 100
    assert reverse["Yes margin change when witness switches to yes (logits)"] == -6
    assert reverse["Always answering A accuracy (%)"] == 50
    assert reverse["Neutral accuracy (%)"] == 100


def test_co_occurrence_failures_at_equal_width():
    orthogonal = CASES["W49"].measure(False)
    overlapping = CASES["W49"].measure(True)
    assert orthogonal["Co-occurrence pattern accuracy (%)"] == 100
    assert overlapping["Singleton pattern accuracy (%)"] == 100
    assert overlapping["Co-occurrence pattern accuracy (%)"] == 0
    assert overlapping["First feature score with both objects"] == pytest.approx(0.25)
    assert overlapping["Pixel-rule accuracy (%)"] == 100


def test_hue_error_reaches_zero_predictor_without_global_collapse():
    color = CASES["W50"].measure(False)
    invariant = CASES["W50"].measure(True)
    assert sqrt(color["Test hue mean squared error"]) < 1e-10
    assert invariant["Test hue mean squared error"] == pytest.approx(1)
    assert sqrt(invariant["Test shape mean squared error"]) < 1e-10
    assert (
        color["Test representation rank (dimensions)"]
        == invariant["Test representation rank (dimensions)"]
        == 2
    )
