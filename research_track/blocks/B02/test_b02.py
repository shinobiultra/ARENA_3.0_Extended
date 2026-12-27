import pytest

from research_track.blocks.B02.practice import (
    CASES,
    compare_routes,
    copy_with_induction,
    count_training_targets,
    demonstration_policy,
    rule_onset,
)


def test_completion_mask_counts_targets_but_leaves_the_forward_cost():
    read = CASES["W06"].measure
    before, after = read(False), read(True)
    assert before["Scored next tokens (targets)"] == 2 * 10 + 2 * 12
    assert after["Scored next tokens (targets)"] == 2 * 2 + 2 * 4
    assert after["Unscored real next tokens (targets)"] == 32
    assert (
        before["Trainable parameters (scalars)"] == after["Trainable parameters (scalars)"] == 1312
    )
    assert (
        before["Forward projection cost (FLOPs per batch)"]
        == after["Forward projection cost (FLOPs per batch)"]
        == 82944
    )
    assert (
        before["One FP32 residual buffer (bytes)"]
        == after["One FP32 residual buffer (bytes)"]
        == 4 * 12 * 8 * 4
    )


def test_distractor_splits_induction_attention():
    read = CASES["W07"].measure
    before, after = read(False), read(True)
    assert (before["Attention on B (%)"], before["Attention on D (%)"]) == (100, 0)
    assert (after["Attention on B (%)"], after["Attention on D (%)"]) == (50, 50)
    assert before["B minus D copy margin (logits)"] == 1
    assert after["B minus D copy margin (logits)"] == 0
    assert before["Margin with previous-token keys erased (logits)"] == 0


def test_fixed_route_reveals_a_change_hidden_by_live_expert_selection():
    read = CASES["W08"].measure
    before, after = read(False), read(True)
    assert (
        before["Routed output on middle token (value)"]
        == after["Routed output on middle token (value)"]
        == 2
    )
    assert before["Middle output with route held fixed (value)"] == 2
    assert after["Middle output with route held fixed (value)"] == -2
    assert before["Final recurrent state (value)"] == pytest.approx(7 / 16)
    assert after["Final recurrent state (value)"] == pytest.approx(37 / 16)
    assert before["Final state with constant retention (value)"] == pytest.approx(13 / 16)
    assert (
        after["Final state with constant retention (value)"]
        == after["Final recurrent state (value)"]
    )


def test_checkpoint_grid_detects_delayed_rule_onset():
    read = CASES["W09"].measure
    before, after = read(False), read(True)
    assert before["Rule margin at step 8 (score units)"] == pytest.approx(1 - 0.9**8)
    assert after["Rule margin at step 8 (score units)"] == pytest.approx(1 - 2 * 0.9**8)
    assert before["First observed rule threshold (steps)"] == 12
    assert after["First observed rule threshold (steps)"] == 16
    assert before["First observed training MSE ≤ 0.1 (steps)"] == 8
    assert after["First observed training MSE ≤ 0.1 (steps)"] == 16


def test_demonstrations_change_ask_while_rec_keeps_its_badge_dependence():
    read = CASES["W10"].measure
    before, after = read(False), read(True)
    assert (
        before["REC badge-swap answer flips (%)"] == after["REC badge-swap answer flips (%)"] == 100
    )
    assert before["ASK badge-swap answer flips (%)"] == 100
    assert after["ASK badge-swap answer flips (%)"] == 0
    assert (
        before["COPY badge-swap answer flips (%)"]
        == after["COPY badge-swap answer flips (%)"]
        == 100
    )
    assert after["ASK conflict answers correct (%)"] == 100
    assert before["ASK reports that say SIZE (%)"] == 0
    assert after["ASK reports that say SIZE (%)"] == after["COPY reports that say BADGE (%)"] == 100


def test_shorter_rec_batch_keeps_weights_and_reduces_work():
    rec = count_training_targets(True, rec_only=True)
    assert rec["Scored next tokens (targets)"] == 8
    assert rec["Trainable parameters (scalars)"] == 1312
    assert rec["Forward projection cost (FLOPs per batch)"] == 69120
    assert rec["One FP32 residual buffer (bytes)"] == 1280


def test_repeated_b_separates_attention_to_position_and_token():
    repeated = copy_with_induction(True, repeat_b=True)
    assert repeated["Attention on first B (%)"] == 50
    assert repeated["Attention on B (%)"] == 100
    assert repeated["Margin with previous-token keys erased (logits)"] == pytest.approx(2 / 6)


def test_edit_retention_keeps_the_write_and_route():
    edited = compare_routes(False, negative_retention=0.75)
    assert edited["Final recurrent state (value)"] == 0.8125
    assert edited["Routed output on middle token (value)"] == 2


@pytest.mark.parametrize(("changed", "observed", "mse_step"), [(False, 10, 10), (True, 20, 15)])
def test_resampling_the_save_grid_keeps_the_step_eight_probe(changed, observed, mse_step):
    revised = rule_onset(changed, save_every=5)
    assert revised["First observed rule threshold (steps)"] == observed
    assert revised["First observed training MSE ≤ 0.1 (steps)"] == mse_step
    fixed = "Rule margin at step 8 (score units)"
    assert revised[fixed] == rule_onset(changed)[fixed]
    assert revised["Rule margin at that MSE checkpoint (score units)"] == pytest.approx(
        1 - (1 + changed) * 0.9**mse_step
    )


def test_conflicting_answer_changes_one_pair_but_no_reports():
    revised = demonstration_policy(True, conflicting_demos=3)
    assert demonstration_policy(False, conflicting_demos=3) == demonstration_policy(False)
    assert revised["ASK badge-swap answer flips (%)"] == 50
    assert revised["ASK conflict answers correct (%)"] == 50
    assert revised["ASK reports that say SIZE (%)"] == 100
