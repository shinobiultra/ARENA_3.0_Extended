"""Numerical oracles and controls for the optional math workshops."""

import sys

import numpy as np
import pytest

from research_track.labs import math_studio as studio


def test_spectral_ridge_matches_normal_equations_on_a_new_design():
    x = np.array([[1.0, 3.0], [1.0, 1.0], [-1.0, -3.0], [-1.0, -1.0]])
    y = np.array([3.0, 0.0, -3.0, 0.0])
    penalty = 0.7
    expected = np.linalg.solve(x.T @ x + penalty * np.eye(2), x.T @ y)
    np.testing.assert_allclose(studio.ridge_svd(x, y, penalty), expected)
    collinear = x[:, [0, 0]]
    minimum_norm = np.linalg.lstsq(collinear, y, rcond=None)[0]
    np.testing.assert_allclose(studio.ridge_svd(collinear, y, 0), minimum_norm)


def test_high_variance_projection_fails_and_noise_changes_the_ridge_comparison():
    results = studio.ridge_demo()
    assert results["Rank-1 PCA"] == pytest.approx((1, 1))
    assert results["All directions, OLS"] == pytest.approx((0, 1))
    assert results["Raw ridge"] == pytest.approx((0.25, 0.5))
    assert results["Standardized ridge"] == pytest.approx((1 / 676, 626 / 676))


def test_edit_cost_uses_the_physical_metric_and_the_control_cannot_move_a_margin():
    b = np.array([[1, 1, 0], [0, 1, 1]])
    target = np.array([1.0, 0.0])
    covariance = np.diag([9.0, 1.0, 1.0])
    weighted = studio.minimum_cost_edit(b, target, covariance)
    np.testing.assert_allclose(weighted, np.array([18, 1, -1]) / 19)
    np.testing.assert_allclose(b @ weighted, target, atol=1e-12)
    scale = np.diag([2.0, 1.0, 1.0])
    changed_b = b @ np.linalg.inv(scale)
    changed_covariance = scale @ covariance @ scale.T
    changed_edit = studio.minimum_cost_edit(changed_b, target, changed_covariance)
    np.testing.assert_allclose(changed_edit, scale @ weighted)
    euclidean_changed = studio.minimum_cost_edit(changed_b, target, np.eye(3))
    assert euclidean_changed[1] == pytest.approx(2 / 3)
    target_delta, protected_delta, _ = studio.edit_demo()["Norm-matched nullspace sham"]
    assert (target_delta, protected_delta) == pytest.approx((0, 0))
    assert studio.edit_demo()["Target only"][1] == pytest.approx(0.5)


def test_pairing_and_standardization_recover_the_effect_despite_reversed_observed_sign():
    metrics = studio.causal_demo()
    assert metrics["Total effect at image 0"] == -0.75
    assert metrics["Total effect at image 1"] == 3.75
    assert metrics["Paired contrast of effects"] == 4.5
    assert metrics["Unadjusted observational contrast"] == pytest.approx(-1.9, abs=0.03)
    assert (
        metrics["Standardized observational contrast"]
        == metrics["Equal-image paired effect"]
        == 1.5
    )
    assert metrics["Mean mediator swap, cue absent"] == 0
    assert metrics["Mean mediator swap, cue present"] == 1


def test_group_baselines_change_bias_or_variance_at_known_binary_probability():
    p, group = 0.8, 4
    outputs = studio.gradient_demo(p=p, group=group)
    expected = p * (1 - p)
    assert outputs["Raw score"][:2] == pytest.approx((expected, 0.04))
    assert outputs["Expected-reward baseline"][:2] == pytest.approx((expected, 0.12))
    assert outputs["Score-weighted baseline"][:2] == pytest.approx((expected, 0))
    assert outputs["Inclusive centering"][0] == pytest.approx(expected * (1 - 1 / group))
    assert outputs["Leave-one-out centering"][0] == pytest.approx(expected)
    assert outputs["Inclusive centering + SD"][0] == pytest.approx(0.2652471278634939)
    for exact, _, simulated in outputs.values():
        assert simulated == pytest.approx(exact, abs=0.002)
    two = studio.gradient_demo(p=0.5, group=2)
    assert two["Inclusive centering + SD"][0] == two["Raw score"][0] == 0.25
    assert two["Inclusive centering"][0] == 0.125


def test_precision_changes_with_the_mixture_and_conditional_negative_shift():
    outcomes = studio.prevalence_demo()
    assert outcomes["Source mix"][0] == pytest.approx(1500 / 1820)
    assert outcomes["Lower prevalence only"][0] == pytest.approx(150 / 542)
    assert outcomes["Lower prevalence + harder negatives"][0] == pytest.approx(150 / 1032)
    for expected, observed, recall, *_ in outcomes.values():
        assert observed == pytest.approx(expected, abs=0.003)
        assert recall == pytest.approx(0.75, abs=0.012)
    assert outcomes["Source mix"][3] == pytest.approx(
        outcomes["Lower prevalence only"][3], abs=0.001
    )
    assert (
        outcomes["Lower prevalence only"][2] == outcomes["Lower prevalence + harder negatives"][2]
    )
    assert outcomes["Lower prevalence + harder negatives"][3] == pytest.approx(0.09, abs=0.001)
    assert np.isnan(studio.alert_precision(0.02, 0.0, 0.0))


def test_counting_repeated_scene_rows_understates_uncertainty():
    repeated = studio.bootstrap_demo()
    single = studio.bootstrap_demo(copies=1)
    assert repeated.estimate == single.estimate
    assert repeated.scene_interval == pytest.approx(single.scene_interval)
    scene_width = repeated.scene_interval[1] - repeated.scene_interval[0]
    row_width = repeated.row_interval[1] - repeated.row_interval[0]
    assert scene_width / row_width == pytest.approx(np.sqrt(8), rel=0.1)
    assert repeated.scene_normal_coverage == pytest.approx(0.95, abs=0.02)
    assert 0.48 < repeated.row_normal_coverage < 0.55
    assert single.scene_normal_coverage == single.row_normal_coverage


def test_same_observations_can_imply_different_choices_until_the_hidden_edge_is_cut():
    states = np.array([[0.4, 0.4, 1], [0.4, 0.4, -1]])
    coupled = studio.recurrent_margins(states, coupling=1)
    disconnected = studio.recurrent_margins(states, coupling=0)
    np.testing.assert_allclose(coupled, [[0.4, 0.6, 1.5], [0.4, 0.6, -0.5]])
    np.testing.assert_allclose(disconnected, [[0.4, 0.6, 0.5], [0.4, 0.6, 0.5]])
    np.testing.assert_array_equal(coupled[:, :2], disconnected[:, :2])


def test_equal_norm_sensor_controls_noise_distinguishability():
    states = np.array([[0.4, 0.4, 1], [0.4, 0.4, -1]])
    assert studio.sensor_gap(states, eta=0) == 0
    assert studio.sensor_gap(states, eta=0.01) == pytest.approx(0.01999900007499375)
    assert studio.sensor_gap(states, eta=1) == pytest.approx(np.sqrt(2))


def test_temporal_cli_runs_both_controls(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["math_studio", "temporal"])
    studio.main()
    output = capsys.readouterr().out
    assert "0.60 / -0.50" in output
    assert "eta=0.01: 0.019999 / no" in output
    assert "eta=1: 1.414214 / yes" in output
    assert "prevalence |" not in output


def test_matched_covariance_perturbations_separate_direction_and_plane():
    results = studio.eigengap_demo()
    assert results["Small leading gap"] == pytest.approx((0.1, 42.14470343125, 0), abs=1e-12)
    assert results["Large leading gap"] == pytest.approx((0.1, 5.65496623701, 0), abs=1e-12)
    assert results["Perturb across the plane"] == pytest.approx(
        (0.1, 0, np.sin(0.5 * np.arctan(0.2 / 0.8))), abs=1e-12
    )


def test_covariance_geometry_is_invariant_to_shared_basis_change():
    first = np.diag([2.0, 1.0, 0.2])
    second = first + np.array([[0, -0.15, 0.1], [-0.15, 0, 0], [0.1, 0, 0]])
    basis, _ = np.linalg.qr(np.random.default_rng(16).normal(size=(3, 3)))
    assert studio.pca_geometry(basis.T @ first @ basis, basis.T @ second @ basis) == pytest.approx(
        studio.pca_geometry(first, second)
    )
    assert studio.pca_geometry(first, first) == pytest.approx((0, 0))


def test_distance_guarantee_allows_only_the_narrow_example_to_flip():
    narrow, wide = studio.sketch_demo().values()
    assert narrow == pytest.approx((0.4, 0.41, 0.4144, 0.395281, -0.0224))
    assert wide == pytest.approx((0.4, 0.8, 0.4144, 0.7744, 0.352))
    smaller_distortion = studio.sketch_demo(distortion=0.01)["Narrow gap"]
    assert smaller_distortion == pytest.approx((0.4, 0.41, 0.4036, 0.40632025, 0.0019))
    boundary = studio.sketch_demo(distortion=1 / 81)["Narrow gap"]
    assert boundary[-1] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize(
    ("command", "first", "second"),
    [("eigengap", "42.14470", "0.12218"), ("sketch", "0.39528", "0.77440")],
)
def test_new_workshop_cli_runs_the_comparison_and_its_control(
    monkeypatch, capsys, command, first, second
):
    monkeypatch.setattr(sys, "argv", ["math_studio", command])
    studio.main()
    output = capsys.readouterr().out
    assert f"{command} |" in output
    assert first in output
    assert second in output
    assert "ridge |" not in output
