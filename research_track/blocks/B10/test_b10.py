from math import log, sqrt

import pytest

from research_track.blocks.B10.practice import (
    CASES,
    compare_vision_objectives,
    cross_object_and_witness,
    feature_interference,
    image_caption_matching,
    local_patch_matching,
)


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


def test_unequal_textures_keep_both_hits_but_shrink_the_margin():
    before = image_caption_matching(False, texture_strengths=(0.4, 0.8))
    after = image_caption_matching(True, texture_strengths=(0.4, 0.8))
    for row in (before, after):
        assert row["Images matching the right text (out of 2)"] == 2
        assert row["Texts matching the right image (out of 2)"] == 2
        assert row["Texts matching after texture mask (out of 2)"] == 2
    assert before["Text 2's margin for its own image"] == pytest.approx(1.8 - 0.4)
    assert after["Text 2's margin for its own image"] == pytest.approx(0.8 - 0.4)


def test_shifted_neighbors_keep_their_scene():
    raw = CASES["W47"].measure(False)
    weighted = CASES["W47"].measure(True)
    assert raw["Pairs tied on local relevance (out of 8)"] == 8
    assert weighted["Matched-patch local hits (out of 8)"] == 6
    assert weighted["Next-patch local hits (out of 8)"] == 1
    assert weighted["Pairs tied on local relevance (out of 8)"] == 1
    assert weighted["Scenes favoring matched patches (out of 2)"] == 2


def test_reordering_untied_words_keeps_their_identities():
    for changed in (False, True):
        reordered = local_patch_matching(changed, bank=("clock", "room", "cup"))
        assert reordered == local_patch_matching(changed)


def test_bank_order_breaks_top_score_ties_without_relabeling_targets():
    first = ("bowl", "room", "cup", "clock")
    last = ("room", "cup", "clock", "bowl")
    for bank in (first, last):
        assert local_patch_matching(False, bank=bank) == local_patch_matching(False)
    prepended = local_patch_matching(True, bank=first)
    appended = local_patch_matching(True, bank=last)
    for row in (prepended, appended):
        assert row["Patches with a tie for top word (out of 8)"] == 4
        assert row["Scenes favoring matched patches (out of 2)"] == 2
    assert prepended["Matched cup hits (out of 4)"] == 0
    assert appended["Matched cup hits (out of 4)"] == 3
    assert prepended["Matched-patch local hits (out of 8)"] == 3
    assert appended["Matched-patch local hits (out of 8)"] == 6
    assert prepended["Next-patch local hits (out of 8)"] == 0
    assert appended["Next-patch local hits (out of 8)"] == 1
    assert prepended["Pairs tied on local relevance (out of 8)"] == 5
    assert appended["Pairs tied on local relevance (out of 8)"] == 1


def test_witness_weight_sign_is_visible_even_with_constant_accuracy():
    forward = CASES["W48"].measure(False)
    reverse = CASES["W48"].measure(True)
    assert forward["Accuracy (%)"] == reverse["Accuracy (%)"] == 50
    assert forward["Agreement with witness (%)"] - reverse["Agreement with witness (%)"] == 100
    assert reverse["Yes margin change when witness switches to yes (logits)"] == -6
    assert reverse["Always answering A accuracy (%)"] == 50
    assert reverse["Neutral accuracy (%)"] == 100


def test_weaker_before_witness_moves_margins_without_flipping_decisions():
    weak = cross_object_and_witness(False, before_weight=1)
    assert weak["Yes margin change when witness switches to yes (logits)"] == 2
    assert weak["Accuracy (%)"] == weak["Neutral accuracy (%)"] == 100
    assert weak["Agreement with witness (%)"] == weak["Always answering A accuracy (%)"] == 50
    flips = "Decision flips on report swap (out of 4)"
    assert cross_object_and_witness(False)[flips] == 4
    assert weak[flips] == 0
    assert cross_object_and_witness(True, before_weight=1) == cross_object_and_witness(True)


def test_co_occurrence_failures_at_equal_width():
    orthogonal = CASES["W49"].measure(False)
    overlapping = CASES["W49"].measure(True)
    assert orthogonal["Co-occurrence pattern accuracy (%)"] == 100
    assert overlapping["Singleton pattern accuracy (%)"] == 100
    assert overlapping["Co-occurrence pattern accuracy (%)"] == 0
    assert overlapping["First feature score with second object only"] == -0.75
    assert overlapping["First feature score with both objects"] == pytest.approx(0.25)
    assert overlapping["Perfect input accuracy (stipulated, %)"] == 100


def test_positive_overlap_creates_false_positives_in_both_singletons():
    assert feature_interference(False, after_overlap=0.75) == feature_interference(False)
    positive = feature_interference(True, after_overlap=0.75)
    assert positive["Empty pattern accuracy (%)"] == 100
    assert positive["Singleton pattern accuracy (%)"] == 0
    assert positive["Co-occurrence pattern accuracy (%)"] == 100
    assert positive["First feature score with second object only"] == 0.75
    assert positive["First feature score with both objects"] == pytest.approx(1.75)
    assert positive["Perfect input accuracy (stipulated, %)"] == 100


def test_overlap_must_be_feasible_and_exceed_threshold_to_trigger_false_positives():
    assert feature_interference(True, after_overlap=0.5)["Singleton pattern accuracy (%)"] == 100
    with pytest.raises(ValueError, match="unit vectors"):
        feature_interference(True, after_overlap=1.1)


def test_hue_error_reaches_zero_predictor_without_global_collapse():
    color = CASES["W50"].measure(False)
    invariant = CASES["W50"].measure(True)
    assert sqrt(color["Test hue mean squared error"]) < 1e-10
    assert invariant["Hue head weight on shape"] == pytest.approx(0)
    assert invariant["Test hue mean squared error"] == pytest.approx(1)
    assert sqrt(invariant["Test shape mean squared error"]) < 1e-10
    assert (
        color["Test representation rank (dimensions)"]
        == invariant["Test representation rank (dimensions)"]
        == 2
    )


def test_shape_shortcut_breaks_on_reversed_hues_in_the_brightness_arm_only():
    assert compare_vision_objectives(False, reverse_hue=True) == compare_vision_objectives(False)
    shifted = compare_vision_objectives(True, reverse_hue=True)
    assert shifted["Hue head weight on shape"] == pytest.approx(1)
    assert shifted["Test hue mean squared error"] == pytest.approx(4)
    assert shifted["Test shape mean squared error"] == pytest.approx(0)
    assert shifted["Test representation rank (dimensions)"] == 2
