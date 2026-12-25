import math

import pytest

from research_track.blocks.B01.practice import CASES


def test_retrieval_stays_fixed_while_the_swap_becomes_causal():
    read = CASES["W01"].measure
    before, after = read(False), read(True)
    assert before["Locally correct neighbors (%)"] == after["Locally correct neighbors (%)"] == 50
    assert after["Sky top cosine (unitless)"] == pytest.approx(0.8)
    assert before["Answers changed by patch swap (%)"] == 0
    assert after["Answers changed by patch swap (%)"] == 100


def test_balancing_badge_does_not_remove_it_from_the_state():
    read = CASES["W02"].measure
    before, after = read(False), read(True)
    assert before["Badge probe accuracy (%)"] == after["Badge probe accuracy (%)"] == 100
    assert before["Answer flips under badge swap (%)"] == 100
    assert after["Answer flips under badge swap (%)"] == 0
    assert before["Correct-answer score drop (score units)"] == pytest.approx(72 / 55)
    assert after["Correct-answer score drop (score units)"] == pytest.approx(0, abs=1e-12)


def test_value_edit_propagates_only_within_the_mask():
    read = CASES["W03"].measure
    for changed in (False, True):
        table = read(changed)
        assert table["Max difference from token calculation (logits)"] < 1e-12
        assert table["Largest earlier change (logits)"] == 0
    assert read(False)["Last position logit-gap change (logits)"] == 0
    assert read(True)["Last position logit-gap change (logits)"] == pytest.approx(
        2 / (math.exp(1 / math.sqrt(2)) + 2)
    )


def test_badge_twins_preserve_the_signed_answer_gap():
    read = CASES["W04"].measure
    before, after = read(False), read(True)
    assert before["Mean decoded badge score"] == pytest.approx(1)
    assert after["Mean decoded badge score"] == pytest.approx(-1)
    for table in (before, after):
        assert table["Badge-only answer accuracy (%)"] == 50
        assert table["Badge probe accuracy (%)"] == 100
        assert table["Mean correct-answer margin (logits)"] == 5
        assert table["A minus B on the four-object A win (logits)"] == 4


def test_log_reward_moves_blue_below_the_group_mean():
    read = CASES["W05"].measure
    before, after = read(False), read(True)
    assert before["Selected squared error (activation units squared)"] == 4
    assert after["Selected squared error (activation units squared)"] == 1
    assert before["Truth of selected word (%)"] == 100
    assert after["Truth of selected word (%)"] == 0
    assert after["Blue advantage with negative error (SD)"] > 0
    assert after["Blue advantage with negative log error (SD)"] < 0
