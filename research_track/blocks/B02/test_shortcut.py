"""Checks for the matched-checkpoint experiment on the actual badge transformer."""

import numpy as np
import pytest

from research_track.blocks.B02 import shortcut
from research_track.labs import badge


def test_token_budget_matches_actual_records_and_parameter_storage():
    report = shortcut.token_budget()
    assert report["vocabulary"] == 44
    assert report["parameters"] == 7104
    assert report["parameter_bytes"] == 7104 * 8

    rec = report["stages"]["REC"]
    assert rec["example"] == "BOS REC A N09 B N23 BADGE A PICK B EOS"
    assert (rec["row_tokens"], rec["context"], rec["targets_per_row"]) == (11, 10, 10)
    assert rec["training_targets"] == 350 * 32 * 10

    ask = report["stages"]["ASK"]
    copy = report["stages"]["COPY"]
    assert (ask["row_tokens"], ask["context"], ask["targets_per_row"]) == (13, 12, 4)
    assert copy["example"].endswith("PICK A WHY BADGE EOS")
    assert ask["training_rows"] + copy["training_rows"] == 650 * 32
    assert ask["training_targets"] + copy["training_targets"] == 650 * 32 * 4
    assert ask["forward_macs_per_row"] > rec["forward_macs_per_row"]


def test_training_draw_is_matched_except_for_the_badge():
    train, _, _ = badge.splits()
    low = badge.sample(np.random.default_rng(19), train, 192, "REC", 0.5)
    high = badge.sample(np.random.default_rng(19), train, 192, "REC", 0.9)
    cue = shortcut.BADGE_POSITION
    np.testing.assert_array_equal(np.delete(low, cue, axis=1), np.delete(high, cue, axis=1))
    blanks = low[:, cue] == badge.ID["BLANK"]
    np.testing.assert_array_equal(blanks, high[:, cue] == badge.ID["BLANK"])
    low_agree = low[:, cue] == low[:, 9]
    high_agree = high[:, cue] == high[:, 9]
    assert np.all(high_agree[low_agree])
    assert high_agree.sum() > low_agree.sum()


def test_induction_rule_loses_to_recency_with_a_distractor():
    tokens = ("lamp", "blue", "bell", "lamp", "red", "drum", "lamp")
    assert shortcut.copy_from_predecessor(("lamp", "blue", "bell", "lamp"))["answer"] == "blue"
    assert shortcut.copy_from_predecessor(tokens)["matches"] == [1, 4]
    assert shortcut.copy_from_predecessor(tokens)["answer"] == "red"
    assert shortcut.copy_from_predecessor(tokens, (2,))["answer"] == "red"
    assert shortcut.copy_from_predecessor(tokens, (4,))["answer"] == "blue"
    assert shortcut.copy_from_predecessor(tokens, (1, 4))["answer"] is None


def test_evaluation_holds_the_true_answer_fixed_under_badge_swaps():
    pairs = np.array([[9, 23], [7, 8]])
    rec, truth, cues = shortcut.make_panel(pairs, "REC")
    ask, ask_truth, ask_cues = shortcut.make_panel(pairs, "ASK")
    copy, copy_truth, copy_cues = shortcut.make_panel(pairs, "COPY")
    np.testing.assert_array_equal(rec[:, 9], truth)
    np.testing.assert_array_equal(ask[:, 9], ask_truth)
    np.testing.assert_array_equal(copy[:, 9], copy_cues)
    np.testing.assert_array_equal(truth, copy_truth)
    np.testing.assert_array_equal(cues[::2], badge.A)
    np.testing.assert_array_equal(ask_cues[1::2], badge.B)
    np.testing.assert_array_equal(rec[::2, [3, 5]], rec[1::2, [3, 5]])


def test_checkpoint_schedule_matches_original_optimizer_and_updates():
    train, _, _ = badge.splits()
    original = badge.initialize(3)
    traced = badge.initialize(3)
    badge.train(original, train, 19, "REC", 0.9, 7, lambda *_: None)
    steps = dict(shortcut.trajectory(traced, train, 19, "REC", 0.9, (0, 3, 7)))
    assert list(steps) == [0, 3, 7]
    np.testing.assert_array_equal(steps[0]["E"], badge.initialize(3)["E"])
    assert not np.shares_memory(steps[7]["E"], traced["E"])
    for key in original:
        np.testing.assert_array_equal(traced[key], original[key])


def test_onset_requires_a_second_save_above_threshold():
    checkpoint_gaps = [(0, 0.2), (10, 0.6), (30, 0.3), (90, 0.51), (175, 0.53)]
    rows = [{"step": step, "cue_gap": gap} for step, gap in checkpoint_gaps]
    assert shortcut.onset(rows[:4]) is None
    assert shortcut.onset(rows) == [30, 90]
    assert shortcut.onset(rows, threshold=0.7) is None


def test_hybrid_replays_hold_the_named_recipient_component_fixed():
    weights = badge.initialize(3)
    pairs = np.array([[9, 23], [7, 8]])
    rows, _, _ = shortcut.make_panel(pairs, "REC")
    prompts = rows[:, : badge.PICK + 1]
    donors, recipients = prompts[::2], prompts[1::2]
    donor_routes, donor_values = shortcut.pick_routes(weights, donors)
    recipient_routes, recipient_values = shortcut.pick_routes(weights, recipients)

    def mean_pick_margin(patch=None):
        logits = badge.run(weights, recipients, patch)[0][:, badge.PICK]
        return float((logits[:, badge.A] - logits[:, badge.B]).mean())

    baseline = mean_pick_margin()
    # Sum over the source positions with recipient then donor weights, respectively.
    values_only = (recipient_routes.transpose(0, 2, 1)[..., None] * donor_values).sum(axis=1)
    routes_only = (donor_routes.transpose(0, 2, 1)[..., None] * recipient_values).sum(axis=1)
    expected_values = mean_pick_margin((slice(None), values_only)) - baseline
    expected_routes = mean_pick_margin((slice(None), routes_only)) - baseline
    assert expected_values > 0 > expected_routes

    effects = shortcut.route_effects(weights, pairs)
    assert effects["fixed_recipient_route"] == pytest.approx(expected_values)
    assert effects["route_only"] == pytest.approx(expected_routes)


@pytest.fixture(scope="module")
def observed():
    return shortcut.experiment([3], 0.9, 19)


def test_training_and_attention_replay_on_actual_checkpoints(observed):
    balanced, correlated = observed["branches"]
    assert balanced["rec"][0] == correlated["rec"][0]
    assert balanced["absolute_onset"] == [0, 0]
    assert correlated["excess_over_50pct"][0]["cue_gap"] == 0
    assert correlated["excess_onset"] == [10, 30]
    assert correlated["rec"][-1]["loss"] < correlated["rec"][0]["loss"]
    assert correlated["rec"][-1]["cue_gap"] > balanced["rec"][-1]["cue_gap"]

    route = correlated["route_effects"]
    assert abs(route["self"]) < 1e-10
    assert route["combined"] == pytest.approx(correlated["rec"][-1]["cue_gap"])
    low, high = route["combined_pair_interval"]
    assert low < route["combined"] < high
    assert route["fixed_recipient_route"] > 0

    rec_before = correlated["rec"][-1]
    rec_at_sft_zero = correlated["sft"][0]["REC"]
    assert {key: value for key, value in rec_before.items() if key != "step"} == rec_at_sft_zero
    endpoint = correlated["sft"][-1]
    assert endpoint["COPY"]["badge_follow"] > endpoint["ASK"]["badge_follow"]
    assert endpoint["ASK"]["size_reason"] > endpoint["COPY"]["size_reason"]
