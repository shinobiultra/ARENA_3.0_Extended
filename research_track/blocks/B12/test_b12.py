import pytest

from research_track.blocks.B12.practice import CASES


def test_hard_negatives_break_top_k_claim_while_recall_holds():
    easy = CASES["W56"].measure(False)
    hard = CASES["W56"].measure(True)
    assert easy["Top two true positives (count)"] == 2
    assert hard["Top two true positives (count)"] == 0
    assert hard["Precision at frozen threshold (%)"] == 50
    assert hard["Recall at frozen threshold (%)"] == 100


def test_alert_deadline_and_cost_do_not_count_the_same_events():
    permissive = CASES["W57"].measure(False)
    strict = CASES["W57"].measure(True)
    assert permissive["Event alerts by the deadline (out of 10)"] == 8
    assert strict["Event alerts by the deadline (out of 10)"] == 5
    assert strict["Event alerts after deadline (count)"] == 1
    assert permissive["Review time spent on false alerts (minutes)"] == 30
    assert strict["Review time spent on false alerts (minutes)"] == 6


def test_more_channels_at_fixed_threshold_correct_two_distinct_errors():
    cheap = CASES["W58"].measure(False)
    expanded = CASES["W58"].measure(True)
    assert (
        cheap["Ordinary positive cases alerted (out of 2)"]
        == expanded["Ordinary positive cases alerted (out of 2)"]
        == 2
    )
    assert cheap["Rare positive cases alerted (out of 1)"] == 0
    assert expanded["Rare positive cases alerted (out of 1)"] == 1
    assert cheap["False alerts (out of 3 negative cases)"] == 1
    assert expanded["False alerts (out of 3 negative cases)"] == 0
    assert expanded["Channel readings (count)"] == 3 * cheap["Channel readings (count)"]


def test_label_translation_breaks_lexical_match_only():
    english = CASES["W59"].measure(False)
    spanish = CASES["W59"].measure(True)
    assert english["English exact-word local hits (out of 8)"] == 6
    assert spanish["English exact-word local hits (out of 8)"] == 0
    assert spanish["Bilingual local hits (out of 8)"] == 6
    assert spanish["Bilingual scene-relevant hits (out of 8)"] == 8
    assert spanish["Cup precision in balanced scenes (%)"] == 75
    assert spanish["Expected cup precision at 10% prevalence (%)"] == pytest.approx(25)


def test_controlled_background_swap_distinguishes_reader_and_model():
    agreement = CASES["W60"].measure(False)
    conflict = CASES["W60"].measure(True)
    assert agreement["Object decision accuracy (%)"] == 100
    assert conflict["Object decision accuracy (%)"] == 0
    assert conflict["Local reader accuracy (%)"] == 100
    assert conflict["Mean absolute change under object swap (logits)"] == 2
    assert conflict["Mean absolute change under background swap (logits)"] == 4
