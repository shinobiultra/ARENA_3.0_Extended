import numpy as np
import pytest

from . import followup as study


def test_context_twins_share_one_foreground():
    scenes = study.Scenes.generate(20, seed=4)
    np.testing.assert_array_equal(scenes.context[:, 0], scenes.foreground)
    np.testing.assert_array_equal(scenes.context[:, 1], ~scenes.foreground)
    design = scenes.design()
    np.testing.assert_array_equal(design[:, 0, 0], design[:, 1, 0])
    np.testing.assert_array_equal(design[:, 0, 1], -design[:, 1, 1])
    np.testing.assert_array_equal(design[:, 0, 0], scenes.local[:, 0])


def test_legacy_repeats_same_initialization_and_context_changes_predictions():
    train = study.Scenes.generate(320, seed=112)
    test = study.Scenes.generate(160, seed=312)
    original = study.fit_locator(train, data_seed=12, init_seed=12)
    repeated = study.fit_locator(train, data_seed=12, init_seed=12)
    other = study.fit_locator(train, data_seed=12, init_seed=13)
    np.testing.assert_array_equal(original, repeated)
    _, events, _ = study.localization(test, original)
    _, new_events, _ = study.localization(test, other)
    assert events[:, 1].mean() - events[:, 0].mean() > 0.75
    assert events[:, 1].mean() - new_events[:, 1].mean() > 0.25


def test_deadline_is_inclusive_and_queue_cannot_change_raw_recall():
    scores = np.array([[0.7, 0.8], [0.6, 0.4]])
    events = np.array([[True, True], [False, True]])
    normal = study.alert_counts(scores, events, np.array([[10.0, 11], [6.0, 3.0]]), 0.6, 10)
    slower = study.alert_counts(scores, events, np.full((2, 1), 12.0), 0.6, 10)
    assert normal == study.Alerts(1, 1, 1, 3, 1)
    assert slower == study.Alerts(0, 2, 1, 3, 1)


def test_calibration_keeps_tied_negatives_within_budget():
    scores = np.array([0.75, 0.75, 0.3, 0.2, 0.9])
    events = np.array([False, False, False, False, True])
    cutoff = study.calibration_cutoff(scores, events, 0.25)
    assert cutoff > 0.75
    assert (scores >= cutoff).tolist() == [False, False, False, False, True]
    with pytest.raises(ValueError, match="needs negatives"):
        study.calibration_cutoff(scores, np.ones_like(events), 0.25)


def test_lower_prevalence_changes_precision_without_changing_conditional_rates():
    assert study.precision(*study.expected_counts(0.8, 0.2, 0.5)) == pytest.approx(0.8)
    assert study.expected_counts(0.8, 0.2, 0.01) == pytest.approx((8.0, 198.0))
    assert np.isnan(study.precision(0, 0))


def test_score_transform_preserves_order_but_changes_fixed_threshold_alerts():
    scores = np.array([0.30, 0.75, 0.90])
    np.testing.assert_array_equal(np.argsort(scores), np.argsort(scores**2))
    assert (scores >= 0.70).tolist() == [False, True, True]
    assert (scores**2 >= 0.70).tolist() == [False, False, True]
    np.testing.assert_array_equal(scores >= 0.70, scores**2 >= 0.70**2)


def test_language_mapping_and_task_target_are_independent():
    outputs = np.array([[True, False], [True, True]])
    original = study.transfer_labels(outputs, translated=False, bilingual=False)
    unsupported = study.transfer_labels(outputs, translated=True, bilingual=False)
    translated = study.transfer_labels(outputs, translated=True, bilingual=True)
    np.testing.assert_array_equal(original, translated)
    assert not unsupported.any()
    local = np.array([[True, True], [False, False]])
    anywhere = np.array([[True, True], [True, False]])
    assert study.score_labels(translated, local).sum() == 1
    assert study.score_labels(translated, anywhere).sum() == 2


def test_transfer_reports_anywhere_target_prevalence_per_twin(capsys):
    train = study.Scenes.generate(320, seed=112)
    transfer = study.Scenes.generate(32, seed=412)
    weight = study.fit_locator(train, data_seed=12, init_seed=12)

    study.review_transfer(transfer, weight, seed=12, prevalence=0.01)

    reported = capsys.readouterr().out
    foreground, anywhere = reported.split("Four views minus legacy (anywhere):")
    assert "changed context: 16/32 positive; four views 32/32, legacy 4/32 correct" in foreground
    assert "aligned: 16/32 positive; four views 32/32, legacy 32/32 correct" in anywhere
    assert "changed context: 32/32 positive; four views 16/32, legacy 18/32 correct" in anywhere
    assert anywhere.startswith(" -3.1% across 32 scenes")


def test_paired_interval_is_reproducible_at_the_scene_level():
    assert study.paired_interval(np.full(4, 0.5), 17) == (0.5, 0.5)
    low, high = study.paired_interval(np.array([-0.5, 0.5, 0.5, 0.5]), 17)
    assert low < 0 < high
    with pytest.raises(ValueError, match="per-scene"):
        study.paired_interval(np.zeros((4, 2)), 17)


def test_blind_output_leaves_names_for_reveal(capsys):
    scenes = study.Scenes.generate(160, seed=312)
    weight = study.fit_locator(study.Scenes.generate(320, seed=112), 12, 12)
    study.review_blind(scenes, weight, seed=12, reveal=False)
    blind = capsys.readouterr().out
    assert blind.startswith("A:")
    assert "B:" in blind and "legacy labeler" not in blind and "four-view reader" not in blind
    study.review_blind(scenes, weight, seed=12, reveal=True)
    reveal = capsys.readouterr().out
    assert "A = four-view reader" in reveal
    assert "B = legacy labeler" in reveal
    assert "changed margin=" in reveal


def test_locator_checkpoints_match_short_fit_and_converge_to_same_weights():
    train = study.Scenes.generate(320, seed=112)
    test = study.Scenes.generate(160, seed=312)
    endpoints = []
    for init in (12, 13, 14):
        path = study.locator_checkpoints(train, 12, init, steps=(40, 200, 1_000))
        np.testing.assert_array_equal(path[40][0], study.fit_locator(train, 12, init))
        assert path[1_000][1] < path[200][1] < path[40][1]
        weight, gradient_norm = path[1_000]
        assert gradient_norm < 1e-8
        _, errors, _ = study.localization(test, weight)
        assert np.count_nonzero(~errors[:, 1]) == 18
        endpoints.append(weight)

    for weight in endpoints[1:]:
        np.testing.assert_allclose(weight, endpoints[0], rtol=0, atol=1e-8)


def test_capacity_matched_queue_ranks_eligible_alerts_and_preserves_its_fast_slots():
    scores = np.array([[0.90, 0.60], [0.85, 0.40], [0.70, 0.55]])
    occluded = np.array([False, True, True])[:, None]
    normal = study.queue_times(scores, ~occluded, threshold=0.55, fast_slots=2)
    occlusion = study.queue_times(scores, occluded, threshold=0.55, fast_slots=2)
    np.testing.assert_array_equal(normal, [[6, 6], [12, np.inf], [12, 12]])
    np.testing.assert_array_equal(occlusion, [[12, 12], [6, np.inf], [6, 12]])
    assert (normal <= 10).sum() == (occlusion <= 10).sum() == 2

    # Without enough preferred rows, the queue fills its leftover slot from the other group.
    short = study.queue_times(scores, ~occluded, threshold=0.60, fast_slots=3)
    np.testing.assert_array_equal(short, [[6, 6], [6, np.inf], [12, np.inf]])


def test_transfer_interval_keeps_opposite_twin_effects_together(capsys):
    foreground = np.array([False, False, False, False, True, True])
    local = np.broadcast_to(np.where(foreground, 1.0, -1.0)[:, None], (len(foreground), 4))
    scenes = study.Scenes(foreground, np.zeros(len(foreground), dtype=bool), local)
    # On a no-foreground scene, the four-view and legacy answers are both
    # right once and wrong once, but on opposite twins. Pooling scenes must
    # therefore give a zero paired interval even though row differences vary.
    study.review_transfer(scenes, np.array([0.0, 0.0, 1.0]), seed=12, prevalence=0.01)

    anywhere = next(
        line for line in capsys.readouterr().out.splitlines() if "minus legacy (anywhere)" in line
    )
    assert anywhere.endswith("95% paired interval [+0.0%, +0.0%]")


def test_deadline_report_matches_total_fast_alerts_before_comparing_utility(capsys):
    train = study.Scenes.generate(320, seed=112)
    test = study.Scenes.generate(160, seed=312)
    labels, events, _ = study.localization(test, study.fit_locator(train, 12, 12))
    study.review_deadline(test, events, study.risk_scores(test, labels, 4), deadline=10)

    _, matched = capsys.readouterr().out.split("Matched capacity (20 fast slots per queue):")
    normal, occluded = matched.strip().splitlines()
    assert "20 alerts by deadline, 20 true (0 occluded)" in normal
    assert "20 alerts by deadline, 19 true (19 occluded)" in occluded
    assert normal.endswith("timely utility 20")
    assert occluded.endswith("timely utility 190")
