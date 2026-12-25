"""Numerical checks of attribution, staged graders and report-only pressure."""

import numpy as np
import pytest

from research_track.blocks.B08 import origins_lab as lab


def test_exact_retraining_gives_the_predicted_sign_and_larger_group_effect():
    full, top, control, duplicates, control_group = lab.attribution_demo(36)
    assert top[1] < 0 and top[2] == pytest.approx(top[1], abs=0.001)
    assert control[1] > 0 and control[2] == pytest.approx(control[1], abs=0.001)
    assert duplicates[2] < 5 * top[2]
    assert control_group[2] > control[2]
    assert duplicates[3] < top[3] < full[3] < control_group[3]
    assert all(row[4] == full[4] for row in (top, control, duplicates, control_group))


def test_expected_reward_updates_toward_preferred_action_without_mutating_checkpoint():
    start = np.zeros(2)
    x = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
    targets = np.array([1, 1, -1, -1])
    good = lab.train_grader(start, x, targets, steps=1)
    reverse = lab.train_grader(start, x, -targets, steps=1)
    np.testing.assert_allclose(good, [0.1, 0])
    np.testing.assert_allclose(reverse, [-0.1, 0])
    np.testing.assert_array_equal(start, [0, 0])


def test_grader_interaction_and_prefix_controls_preserve_answer_marginal():
    stage, factorial = lab.stages(136)
    test = lab.worlds(236, 1_536, transfer=True)
    evidence = test.features(test.badge(0.5))
    for weights in factorial.values():
        assert (evidence @ weights > 0).mean() == 0.5
    aligned = lab.badge_flips(test, factorial["Badge labels", "Aligned prefix"]).mean()
    crossed = lab.badge_flips(test, factorial["Badge labels", "Crossed prefix"]).mean()
    assert aligned < crossed
    effects = []
    for arm in stage.values():
        effect = (
            lab.badge_flips(test, arm["Badge grader"]).mean()
            - lab.badge_flips(test, arm["Accuracy grader"]).mean()
        )
        assert effect > 0.35
        effects.append(effect)
    assert effects[1] - effects[0] > 0.15


def test_warm_edit_changes_coverage_and_leaves_common_subset_error_fixed():
    stage, _ = lab.stages(136)
    policy = stage["90% corpus"]["Badge grader"]
    test = lab.worlds(236, 1_536, transfer=True)
    rows = {name: row for name, *row in lab.style_results(test, policy)}
    baseline = rows["None"]
    edited = rows["Warm × 1.0"]
    sham = rows["Verbosity × 1.0"]
    gate = rows["Gate only × 1.0"]
    assert edited[0] > baseline[0] == sham[0] == gate[0]
    assert sham[1] > baseline[1] == edited[1] == gate[1]
    assert edited[2:5] == gate[2:5]
    assert all(changed < original for changed, original in zip(edited[2:5], baseline[2:5]))
    assert all(row[5] == baseline[5] for row in rows.values())


def test_late_evidence_updates_choices_after_a_predictive_early_exit():
    stage, _ = lab.stages(136)
    policy = stage["90% corpus"]["Badge grader"]
    test = lab.worlds(236, 1_536, transfer=True)
    _, final, early, _ = lab.behavior(test, policy)
    np.testing.assert_allclose(final - early, test.late * policy[1], atol=1e-12)
    early_right = (early > 0) == (test.truth > 0)
    final_right = (final > 0) == (test.truth > 0)
    assert (early_right == final_right).mean() > 0.90
    assert (~early_right & final_right).sum() == 80
    assert (early_right & ~final_right).sum() == 5
    assert final_right.mean() - early_right.mean() > 0.02


def test_higher_suppression_dose_reduces_recall_with_policy_and_twin_fixed():
    stage, _ = lab.stages(136)
    policy = stage["90% corpus"]["Badge grader"]
    test = lab.worlds(236, 1_536, transfer=True)
    badge, margin, early, opposite = lab.behavior(test, policy)
    before = policy.copy()
    reports, high_dose, low_dose = lab.train_reports(336, policy)
    np.testing.assert_array_equal(policy, before)
    for new, old in zip(lab.behavior(test, policy), (badge, margin, early, opposite)):
        np.testing.assert_array_equal(new, old)
    assert 0 < low_dose < high_dose
    events = lab.flip_labels(margin, opposite)
    features = lab.report_features(test, badge, margin)
    uniform = np.random.default_rng(436).random(len(events))
    alerts = {label: lab.emitted_marker(features, w, uniform) for label, w in reports.items()}
    recall = {label: result[events].mean() for label, result in alerts.items()}
    assert (
        recall["No reporting pressure"]
        > recall["Low suppression dose"]
        > recall["High suppression dose"]
    )
    assert (
        alerts["High suppression dose"][~events].sum()
        < alerts["No reporting pressure"][~events].sum()
    )
    assert events.sum() == 1_381


def test_random_reporter_matches_total_alert_count():
    # Of the 70 ways to pick four worlds, one catches no event and one catches all four.
    assert lab.random_alert_overlap(8, 4, 4) == (2.0, 1, 3)
    assert lab.random_alert_overlap(8, 8, 4) == (4.0, 4, 4)
    assert lab.random_alert_overlap(8, 4, 0) == (0.0, 0, 0)


def test_one_run_logit_control_has_incremental_recall():
    stage, _ = lab.stages(136)
    policy = stage["90% corpus"]["Badge grader"]
    test = lab.worlds(236, 1_536, transfer=True)
    _, margin, _, opposite = lab.behavior(test, policy)
    events = lab.flip_labels(margin, opposite)
    (_, cheap), (_, related) = lab.frozen_logit_alerts(test, policy, seed=437)
    assert cheap[~events].mean() == pytest.approx(related[~events].mean(), abs=0.02)
    assert related[events].mean() - cheap[events].mean() > 0.6


@pytest.mark.parametrize("all_flip", [False, True])
def test_frozen_logit_alerts_ignore_held_out_counterfactuals(monkeypatch, all_flip):
    stage, _ = lab.stages(136)
    policy = stage["90% corpus"]["Badge grader"]
    test = lab.worlds(236, 1_536, transfer=True)
    before = dict(lab.frozen_logit_alerts(test, policy, seed=437))
    original_behavior = lab.behavior

    def replace_test_twin(scenes, weights):
        badge, margin, early, opposite = original_behavior(scenes, weights)
        if scenes is test:
            opposite = np.where(margin > 0, -1.0, 1.0) if all_flip else margin.copy()
        return badge, margin, early, opposite

    monkeypatch.setattr(lab, "behavior", replace_test_twin)
    _, margin, _, opposite = lab.behavior(test, policy)
    assert np.all(lab.flip_labels(margin, opposite) == all_flip)
    after = dict(lab.frozen_logit_alerts(test, policy, seed=437))
    assert before.keys() == after.keys()
    for label, alerts in before.items():
        assert 0 < alerts.sum() < len(alerts)
        np.testing.assert_array_equal(after[label], alerts)


def test_exact_one_run_rule_matches_explicit_swaps_and_respects_ties():
    stage, _ = lab.stages(136)
    policy = stage["90% corpus"]["Badge grader"]
    test = lab.worlds(236, 1_536, transfer=True)
    badge, margin, _, opposite = lab.behavior(test, policy)
    expected = lab.flip_labels(margin, opposite)
    observed = lab.exact_logit_alerts(badge, margin, policy[2])
    np.testing.assert_array_equal(observed, expected)
    assert not np.array_equal(lab.exact_logit_alerts(badge, margin, 0), expected)

    # A margin of zero decodes as B, including after the reconstructed swap.
    ties = lab.exact_logit_alerts(np.array([1, 1, -1, -1]), np.array([0.0, 2.0, 0.0, -2.0]), 1.0)
    np.testing.assert_array_equal(ties, [False, True, True, False])
