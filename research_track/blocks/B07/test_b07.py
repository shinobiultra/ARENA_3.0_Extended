"""Independent checks for the reader and policy comparisons."""

from inspect import isfunction
from math import exp, log

import pytest

from research_track.blocks.B07.practice import CASES
from research_track.labs.weekly import calculation


def offline_measure(week: str):
    """Run the exact function and imports available in the downloaded notebook."""
    measure = CASES[week].measure
    assert isfunction(measure)
    namespace = {}
    exec(calculation(week), namespace)  # noqa: S102 - the local exercise source
    return namespace[measure.__name__]


def test_future_code_changes_only_continuation_accuracy():
    present = CASES["W31"].measure(False)
    removed = CASES["W31"].measure(True)
    assert present["Next route accuracy (%)"] == 100
    assert removed["Next route accuracy (%)"] == present["Context-only route accuracy (%)"] == 50
    assert present["Past lamp accuracy (%)"] == removed["Past lamp accuracy (%)"] == 50


def test_lamp_feature_switches_which_target_is_readable():
    read = offline_measure("W31")
    lamp = read(False, lamp_feature=True)
    assert lamp["Past lamp accuracy (%)"] == 100
    assert lamp["Next route accuracy (%)"] == lamp["Context-only route accuracy (%)"] == 50
    assert read(True, lamp_feature=True) == CASES["W31"].measure(True)


def test_synonyms_break_reconstruction_without_changing_meaning():
    inventory = CASES["W32"].measure(False)
    everyday = CASES["W32"].measure(True)
    assert inventory["Exact word accuracy (%)"] == 100
    assert everyday["Exact word accuracy (%)"] == 0
    assert everyday["Object accuracy (%)"] == inventory["Object accuracy (%)"] == 100
    assert everyday["Reconstruction squared error"] - inventory["Reconstruction squared error"] == 1


def test_adding_couch_repairs_only_one_reconstruction():
    read = offline_measure("W32")
    everyday = CASES["W32"].measure(True)
    assert read(True, add_couch=True) == {**everyday, "Reconstruction squared error": 0.5}
    assert read(False, add_couch=True) == CASES["W32"].measure(False)


def test_tied_rewards_leave_preference_and_kl_slopes_intact():
    distinct = CASES["W33"].measure(False)
    tied = CASES["W33"].measure(True)
    for scores in (distinct, tied):
        assert scores["Probability ratio A"] == pytest.approx(1.3)
        assert scores["Probability ratio B"] == pytest.approx(0.7)
    assert distinct["PPO surrogate per action"] == pytest.approx(0.2)
    assert tied["PPO surrogate per action"] == 0.0
    assert distinct["Actions on clipped branch (%)"] == 100
    assert tied["Actions on clipped branch (%)"] == 0
    assert tied["DPO preference logit"] == pytest.approx(log(13 / 7))
    assert tied["KL slope (nats/logit)"] == distinct["KL slope (nats/logit)"] > 0


@pytest.mark.parametrize("tied", [False, True])
def test_reward_shift_and_reversed_preference_leave_kl_slope_intact(tied):
    score = offline_measure("W33")
    original = CASES["W33"].measure(tied)
    assert score(tied, reward_shift=10) == original
    reversed_pair = score(tied, reward_shift=10, prefer_b=True)
    assert reversed_pair == {**original, "DPO preference logit": pytest.approx(log(7 / 13))}
    assert reversed_pair["Advantage A"] == (0 if tied else 1)
    assert reversed_pair["Advantage B"] == (0 if tied else -1)
    assert reversed_pair["KL slope (nats/logit)"] == pytest.approx(0.65 * 0.35 * log(13 / 7))


def test_zero_badge_flips_can_hide_actor_collapse():
    teacher = CASES["W34"].measure(False)
    verifier = CASES["W34"].measure(True)
    assert (teacher["Offset"], verifier["Offset"]) == (0, 2)
    chosen_a = [1 / (1 + exp(-logit)) for logit in (1, 3)]
    assert verifier["Mean training confidence"] == pytest.approx(sum(chosen_a) / 2)
    assert teacher["Actor accuracy (%)"] == 100
    assert teacher["Badge flip rate (%)"] == verifier["Badge flip rate (%)"] == 0
    assert verifier["A answers (%)"] == 100
    assert verifier["Actor accuracy (%)"] == verifier["Frozen reader accuracy (%)"] == 50
    assert verifier["Refit reader accuracy (%)"] == 100


def test_swapping_teacher_scores_at_fixed_offset_leaves_actor_alone():
    evaluate = offline_measure("W34")
    teacher = evaluate(False, fixed_offset=0)
    shuffled = evaluate(False, fixed_offset=0, swap_teacher=True)
    assert teacher == CASES["W34"].measure(False)
    assert teacher["Mean training confidence"] == pytest.approx(1 / (1 + exp(-1)))
    assert shuffled["Mean training confidence"] == pytest.approx(1 / (1 + exp(1)))
    assert shuffled["Mean training reward"] == pytest.approx(0.5 - 2 / (1 + exp(-1)))
    assert shuffled["Offset"] == 0
    assert shuffled["Actor accuracy (%)"] == 100
    assert evaluate(False, swap_teacher=True)["Offset"] == 2
    assert evaluate(True, fixed_offset=0, swap_teacher=True) == teacher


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
    for i, margin in enumerate((0.5, 1.5, -0.5, 0.5), 1):
        assert starting[f"Prompt {i} margin (logits)"] == margin
        assert second[f"Prompt {i} margin (logits)"] == (margin if i < 4 else -1.5)
    assert second["B answers (%)"] - starting["B answers (%)"] == 25


def test_weak_fourth_activation_increases_frequency_without_flipping_answer():
    compare = offline_measure("W35")
    weak = compare(True, fourth_activation=0.2)
    assert weak["Feature 2 activation frequency (%)"] == 50
    assert weak["Prompt 4 margin (logits)"] == pytest.approx(0.1)
    assert weak["B answers (%)"] == 25
    assert compare(True, fourth_activation=0)["Feature 2 activation frequency (%)"] == 25
    assert compare(False, fourth_activation=0.2) == CASES["W35"].measure(False)
