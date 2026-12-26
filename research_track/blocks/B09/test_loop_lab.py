"""Numerical checks for the recurrent model, belief update and monitor controls."""

from dataclasses import replace

import numpy as np
import pytest

from research_track.blocks.B09 import loop_lab as lab


def test_tied_passes_approach_the_evidence_but_reset_cannot_accumulate():
    evidence = np.array([[10.0, -5.0, 0]])
    votes = lab.accumulated_votes(evidence, 3)
    np.testing.assert_allclose(votes[:, 0], [[4, -2, 0], [6.4, -3.2, 0], [7.84, -3.92, 0]])
    reset = lab.accumulated_votes(evidence, 3, reset=True)
    np.testing.assert_allclose(reset, np.repeat(votes[:1], 3, axis=0))


def test_online_inputs_ignore_truth_and_the_neutral_twin():
    scenes = lab.draw_scenes(np.random.default_rng(59), 128, "source")
    trace = lab.run(scenes)
    assert trace.induced_error.any()
    changed_labels = replace(trace, neutral_logits=trace.logits)
    assert not changed_labels.induced_error.any()
    changed_labels = replace(changed_labels, truth=(trace.truth + 1) % 3)
    for reader in lab.READERS:
        np.testing.assert_array_equal(
            lab.monitor_inputs(trace, reader), lab.monitor_inputs(changed_labels, reader)
        )


def test_logit_history_recovers_current_evidence_and_neutral_scores():
    scenes = lab.draw_scenes(np.random.default_rng(59), 128, "heavy-tailed")
    trace = lab.run(scenes)
    evidence, neutral = lab.reconstruct_current_scores(trace.prompt, trace.logits)
    np.testing.assert_allclose(
        evidence, np.broadcast_to(scenes.evidence, evidence.shape), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(neutral, trace.neutral_logits[1:], rtol=0, atol=1e-12)
    badge_bonus = (trace.logits[1:] - neutral)[:, np.arange(len(trace.badge)), trace.badge]
    np.testing.assert_allclose(
        badge_bonus, np.broadcast_to(scenes.strength, badge_bonus.shape), rtol=0, atol=1e-12
    )

    reset = lab.run(scenes, reset=True)
    _, assumed_neutral = lab.reconstruct_current_scores(reset.prompt, reset.logits)
    assert not np.allclose(assumed_neutral, reset.neutral_logits[1:])


def test_history_readers_wait_for_two_passes_and_ignore_future_observations():
    scenes = lab.draw_scenes(np.random.default_rng(62), 128, "source")
    trace = lab.run(scenes)
    altered_logits = trace.logits.copy()
    altered_logits[2:] = 100.0
    altered_activations = trace.activation.copy()
    altered_activations[2:] = 100.0
    altered = replace(trace, logits=altered_logits, activation=altered_activations)
    for reader in lab.HISTORY_READERS:
        features = lab.monitor_inputs(trace, reader)
        np.testing.assert_array_equal(features[:2], lab.monitor_inputs(altered, reader)[:2])
        model = lab.fit_reader(features[1], trace.induced_error)
        assert np.isneginf(lab.read(trace, reader, model, through=1)).all()
        observed = lab.read(trace, reader, model, through=2)
        assert np.isfinite(observed[1]).all()
        np.testing.assert_array_equal(observed, lab.read(altered, reader, model, through=2))


def test_two_pass_forecast_reconstructs_both_final_score_vectors():
    scenes = lab.draw_scenes(np.random.default_rng(59), 128, "heavy-tailed")
    trace = lab.run(scenes)
    neutral, badged, recovered = lab.forecast_final_scores(trace.prompt, *trace.logits[:2])
    np.testing.assert_allclose(recovered, scenes.evidence, rtol=0, atol=1e-12)
    np.testing.assert_allclose(neutral, trace.neutral_logits[-1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(badged, trace.logits[-1], rtol=0, atol=1e-12)


def test_forecast_warnings_use_only_prompt_and_first_two_badged_logits():
    scenes = lab.draw_scenes(np.random.default_rng(62), 128, "source")
    trace = lab.run(scenes)
    poisoned_logits = trace.logits.copy()
    poisoned_logits[2:] = np.nan
    poisoned = replace(
        trace,
        logits=poisoned_logits,
        truth=(trace.truth + 1) % 3,
        activation=np.full_like(trace.activation, np.nan),
        neutral_logits=np.full_like(trace.neutral_logits, np.nan),
    )
    assert np.isneginf(lab.forecast_warning_scores(trace, through=1)).all()
    scores = lab.forecast_warning_scores(trace, through=3)
    assert np.isfinite(scores[1]).all()
    assert np.isneginf(scores[2]).all()
    np.testing.assert_array_equal(scores, lab.forecast_warning_scores(poisoned, through=3))


@pytest.mark.parametrize(
    "seed, detected, false_alarms", [(41, 489, 149), (42, 502, 197), (43, 503, 168)]
)
def test_analytic_forecast_at_locked_source_budget(seed, detected, false_alarms):
    _, calibration, evaluation, *_ = lab.cohorts(seed)
    cal, test = lab.run(calibration), lab.run(evaluation)
    cutoff = lab.cutoff_at_budget(
        lab.forecast_warning_scores(cal, through=2)[1], cal.induced_error, 0.05
    )
    alerted = lab.forecast_warning_scores(test, through=2)[1] > cutoff
    assert int((alerted & test.induced_error).sum()) == detected
    assert int((alerted & ~test.induced_error).sum()) == false_alarms


def test_common_likelihood_switches_winners_and_history_reconstruction_matches():
    priors = np.array([[[0.55, 0.30, 0.15], [0.55, 0.15, 0.30]]])
    posterior = lab.posterior_update(priors, np.array([1, 2, 2]))
    np.testing.assert_allclose(
        posterior[0, :, 0], [[11 / 29, 12 / 29, 6 / 29], [11 / 29, 6 / 29, 12 / 29]]
    )
    np.testing.assert_array_equal(posterior.argmax(axis=-1)[0, :, 0], [1, 2])
    _, readers = lab.alternative_readers(43)
    _, weak = lab.alternative_readers(43, likelihood_scale=0.75)
    for cases in (readers, weak):
        np.testing.assert_allclose(cases["Full state"], cases["Reconstruct from first cue"])
    full = readers["Full state"].argmax(axis=-1)
    weak_full = weak["Full state"].argmax(axis=-1)
    assert (full[:, 0] != full[:, 1]).mean() > (weak_full[:, 0] != weak_full[:, 1]).mean()


def test_different_rival_likelihoods_apply_to_the_correct_class():
    priors = np.array([[[0.55, 0.30, 0.15], [0.55, 0.15, 0.30]]])
    posterior = lab.posterior_update(priors, np.array([[1, 1, 4], [1, 4, 1]]))[0]
    expected = np.array([[[11, 6, 12], [11, 24, 3]], [[11, 3, 24], [11, 12, 6]]], dtype=float)
    expected /= expected.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(posterior, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(posterior.argmax(axis=-1), [[2, 1], [2, 1]])


def test_calibration_uses_negatives_only_and_strict_threshold_handles_ties():
    scores = np.array([1.0, 1.0, 1.0, 2.0, 100.0])
    events = np.array([False, False, False, False, True])
    cutoff = lab.cutoff_at_budget(scores, events, 0.5)
    assert cutoff == 1
    assert (scores[~events] > cutoff).mean() == 0.25


def test_earlier_alert_persists_and_repeat_flags_count_once():
    events = np.array([True, True, False, False])
    scores = np.array([[0.7, 0.3, 0.6, 0.2], [0.2, 0.9, 0.8, 0.2]])
    early = lab.evaluate(scores[:1], 0.5, events)
    late = lab.evaluate(scores, 0.5, events)
    assert early.recall == 0.5
    assert early.event_f1 == 0.5
    assert late.recall == 1
    assert late.false_per_thousand == 250
    assert late.false_positive_rate == 0.5
    assert late.coverage == 0.25
    assert late.risk == 0
    assert late.event_f1 == 0.8
    assert late.mean_first_pass == 1.5


def test_sensor_rotation_preserves_behavior_and_can_be_inverted():
    scenes = lab.cohorts(41)[-1]
    direct = lab.run(scenes)
    rotated = lab.run(scenes, rotate=True)
    np.testing.assert_array_equal(direct.logits, rotated.logits)
    np.testing.assert_array_equal(direct.induced_error, rotated.induced_error)
    recovered = (rotated.activation - lab.SENSOR_OFFSET) @ lab.ROTATION.T
    np.testing.assert_allclose(recovered, direct.activation, atol=1e-12)
    np.testing.assert_array_equal(
        lab.monitor_inputs(rotated, lab.LOGIT_HISTORY),
        lab.monitor_inputs(direct, lab.LOGIT_HISTORY),
    )


def test_refit_beats_threshold_change_on_untouched_family_at_similar_false_alarm_cost():
    source_fit, _, _, target_fit, target_cal, target_test = lab.cohorts(41)
    original, fit, cal, test = (
        lab.run(source_fit),
        *(lab.run(s, rotate=True) for s in (target_fit, target_cal, target_test)),
    )
    name = "With activations"
    results = []
    for split in (original, fit):
        model = lab.fit_reader(
            lab.monitor_inputs(split, name)[lab.FIT_PASS - 1], split.induced_error
        )
        cutoff = lab.cutoff_at_budget(
            lab.read(cal, name, model)[:3].max(axis=0), cal.induced_error, 0.05
        )
        results.append(lab.evaluate(lab.read(test, name, model)[:3], cutoff, test.induced_error))
    recalibrated, refit = results
    assert refit.recall > recalibrated.recall
    assert refit.false_per_thousand == pytest.approx(recalibrated.false_per_thousand, abs=10)


def test_transfer_reports_a_matched_refit_for_the_cheap_reader(capsys):
    source_fit, source_cal, _, target_fit, target_cal, target_test = lab.cohorts(41)
    original, source_validation = lab.run(source_fit), lab.run(source_cal)
    fit, cal, test = (lab.run(s, rotate=True) for s in (target_fit, target_cal, target_test))
    readers = {
        name: lab.fit_reader(
            lab.monitor_inputs(original, name)[lab.FIT_PASS - 1], original.induced_error
        )
        for name in (*lab.HISTORY_READERS, "Prompt + logits", "With activations")
    }
    lab.transfer_comparison(source_validation, fit, cal, test, readers)
    rows = capsys.readouterr().out.splitlines()
    matched = next(row for row in rows if row.startswith("Refit prompt + logits and calibrate"))
    # Independent counts on the default fixture: 104 detected events and 216 false alerts.
    expected_recall = f"{104 / 436:.2%}"
    expected_false_per_thousand = f"{216 / 4096 * 1000:.1f}"
    assert matched.split()[6:8] == [expected_recall, expected_false_per_thousand]
    for label, detected, false_alarms in (
        ("Refit logit history and calibrate", 278, 216),
        ("Refit history + activations", 290, 215),
        ("Two-pass forecast, frozen", 427, 175),
        ("Two-pass forecast, recalibrated", 427, 167),
    ):
        row = next(row for row in rows if row.startswith(label))
        assert row.removeprefix(label).split()[:2] == [
            f"{detected / 436:.2%}",
            f"{false_alarms / 4096 * 1000:.1f}",
        ]
