"""Numerical oracles and controls for the optional math workshops."""

import json
import subprocess
import sys
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb
from pathlib import Path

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
    [
        ("ring", "0.82083", "0.51250"),
        ("slopes", "-0.06250", "0.25000"),
        ("eigengap", "42.14470", "0.12218"),
        ("transport", "0.01000", "1.19000"),
        ("retention", "28.00000 / 50.00000", "0.58621"),
        ("transient", "1.09571", "-0.02240"),
        ("sketch", "0.39528", "0.77440"),
    ],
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


def test_direct_script_still_runs_without_the_package_on_the_path(tmp_path):
    result = subprocess.run(
        [sys.executable, "-E", studio.__file__, "ring"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ring | neighbor recall" in result.stdout


def test_trace_mean_and_variance_over_all_row_signs_on_another_design():
    x = np.array([[1.0, 0.0], [1.0, 2.0], [0.0, -1.0], [0.5, 0.25]])
    # Build the full smoother once by SVD as a check on the batches of solves.
    u, sigma, _ = np.linalg.svd(x, full_matrices=False)
    smoother = (u * (sigma**2 / (sigma**2 + 0.75))) @ u.T
    z = np.array(list(product([-1, 1], repeat=4))).T
    estimates, mse = studio.probe_responses(x, z, penalty=0.75)
    np.testing.assert_allclose(estimates, np.diag(z.T @ smoother @ z))
    np.testing.assert_allclose(mse, ((z - smoother @ z) ** 2).mean(axis=0))
    assert estimates.mean() == pytest.approx(np.trace(smoother))
    np.fill_diagonal(smoother, 0)
    assert estimates.var() == pytest.approx(2 * np.square(smoother).sum())


def test_family_signs_count_the_same_direction_more_than_once():
    aligned, cyclic, scaled, _ = studio.trace_demo().values()
    assert aligned[0] == cyclic[0] == 16
    assert aligned[2:] == pytest.approx((64, 0.25))
    assert scaled[2:] == pytest.approx((4 * 32 * 25 / 26, 1 / 676))
    assert cyclic[2:] == pytest.approx((15.4375, 0.819091796875))
    single = studio.trace_demo(views=1, seed=64, draws=3)
    for exact, row, family, _ in single.values():
        assert (row, family) == pytest.approx((exact, exact))
    assert single["Aligned, scale 1"][0] == pytest.approx(6.4)


def test_tilt_zero_has_a_collision_with_opposite_deletion_effects():
    decoder = studio.tilted_dictionary(0)
    np.testing.assert_allclose(np.linalg.norm(decoder, axis=0), np.ones(5))
    left, right = decoder[:, :2].sum(axis=1), decoder[:, 2:4].sum(axis=1)
    np.testing.assert_allclose(left, right)
    assert (left - decoder[:, 0])[1] == pytest.approx(-1 / np.sqrt(3))
    assert (right - decoder[:, 2])[1] == pytest.approx(1 / np.sqrt(3))
    assert studio.rival_pair_gap(decoder, (0, 1)) == pytest.approx(0, abs=1e-12)


def test_sparse_certificate_can_be_inconclusive_and_refitting_changes_the_noise_test():
    zero, quarter, half = studio.sparse_demo().values()
    assert zero == pytest.approx((1 / 3, 0, 0, 0), abs=1e-12)
    assert quarter == pytest.approx((1 / 4, 1 / 4, 1, np.sqrt(5 / 6)))
    assert half == pytest.approx((1 / 2, -1 / 2, 2, np.sqrt(2 / 3)))
    assert half[-1] < 2 * 0.43 < quarter[-1]
    decoder = studio.tilted_dictionary(0.5)
    y = decoder[:, :2].sum(axis=1)
    rival = (2 / 3) * decoder[:, [0, 4]].sum(axis=1)
    midpoint = (y + rival) / 2
    for candidate in (y, rival):
        assert np.linalg.norm(candidate - midpoint) < 0.43


def test_closest_rival_may_share_an_atom_and_use_another_coefficient():
    # Keep e1 and project e2 onto (0,3,1). The disjoint pair has twice the residual.
    atoms = np.column_stack((np.eye(3), np.array([1, 3, 1]) / np.sqrt(11)))
    assert studio.rival_pair_gap(atoms, (0, 1)) == pytest.approx(1 / np.sqrt(10))
    reordered = atoms[:, [3, 1, 0, 2]]
    assert studio.rival_pair_gap(reordered, (2, 1)) == pytest.approx(1 / np.sqrt(10))


def test_tied_closest_rivals_by_projection():
    rivals = set(combinations(range(5), 2)) - {(0, 1)}
    for tilt, expected in [(0.25, rivals), (0.5, {(i, 4) for i in range(4)})]:
        decoder = studio.tilted_dictionary(tilt)
        target = decoder[:, :2].sum(axis=1)
        best = studio.rival_pair_gap(decoder, (0, 1))
        tied = set()
        for pair in rivals:
            q, _ = np.linalg.qr(decoder[:, pair])
            if np.isclose(np.linalg.norm(target - q @ (q.T @ target)), best):
                tied.add(pair)
        assert tied == expected


@pytest.mark.parametrize(("rate", "copies"), [(0.04, 4), (0.09, 1), (0.25, 2)])
def test_first_crossing_recursion_matches_enumerating_every_short_path(rate, copies):
    # No absorbing-state recursion or log increments in this independent oracle.
    size = 8
    expected = np.zeros(4)
    for path in product([0, 1], repeat=size):
        tails = []
        ratios = []
        for n in range(1, size + 1):
            k = sum(path[:n])
            tails.append(sum(comb(n, j) * 0.04**j * 0.96 ** (n - j) for j in range(k, n + 1)))
            ratios.append(3**k * (11 / 12) ** (n - k))
        probability = rate ** sum(path) * (1 - rate) ** (size - sum(path))
        expected += probability * np.array(
            [tails[-1] <= 0.05, min(tails) <= 0.05, max(ratios) >= 20, max(ratios) ** copies >= 20]
        )
    np.testing.assert_allclose(studio.audit_rejections(rate, size, copies), expected, atol=1e-12)


def test_only_genuine_new_scenes_support_the_likelihood_ratio_bound():
    two = studio.audit_rejections(0.04, scenes=2)
    np.testing.assert_allclose(two, [0.04**2, 0.04, 0, 1 - 0.96**2])
    once, repeated, ratio, copied = studio.audit_rejections(0.04)
    assert ratio < once < 0.05 < repeated < copied
    power = studio.audit_rejections(0.09, copies=1)
    assert power[2] == power[3]
    assert ratio < power[2] < power[0]


@pytest.mark.parametrize(
    ("command", "week", "result"),
    [
        ("ring", "W15", "0.19583"),
        ("slopes", "W23", "5.71607"),
        ("ridge", "W13", "123.07692"),
        ("eigengap", "W18", "0.91287"),
        ("prevalence", "W44", "0.16621"),
    ],
)
def test_extension_runs_in_isolation_and_reveals_its_result_after_the_prediction(
    monkeypatch, capsys, command, week, result
):
    monkeypatch.setattr(sys, "argv", ["math_studio", command, "--extension"])
    studio.main()
    output = capsys.readouterr().out
    header, *measurements = output.strip().splitlines()
    assert header.startswith(f"{command} | ")

    guide = (Path(studio.__file__).parents[1] / "guides/math_studio.md").read_text(encoding="utf-8")
    section = guide.split(f'<a id="{command}"></a>')[1].split('<a id="')[0]
    assert section.count("<details>") == 2
    prompt, answer = section.split(f"### {week} extension")[1].split("<details>")
    assert prompt.index("Make a prediction first") < prompt.index(
        f"math_studio {command} --extension"
    )
    reveal = answer.split("</details>")[0]
    assert result not in prompt and result in reveal
    # Compare every numeric table cell at its published precision.
    table = [line for line in reveal.splitlines() if line.startswith("|")][2:]
    for printed, row in zip(measurements, table, strict=True):
        expected = [float(field.replace("−", "-")) for field in row.split("|")[2:-1]]
        actual = [float(field) for field in printed.split("  ")[-1].split(" / ")]
        assert actual == expected


def test_extension_only_offers_the_worked_comparisons(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["math_studio", "all", "--extension"])
    studio.main()
    out = capsys.readouterr().out
    assert "exact trace" in out and "coherence" in out and "rejection probability" in out
    assert "ring |" in out and "slopes |" in out
    for command in ("bootstrap", "temporal", "transient", "transport", "retention"):
        assert command not in out
    monkeypatch.setattr(sys, "argv", ["math_studio", "sketch", "--extension"])
    with pytest.raises(SystemExit) as exc:
        studio.main()
    assert exc.value.code == 2


def test_changed_inputs_reject_undefined_comparisons():
    with pytest.raises(ValueError, match="views"):
        studio.trace_demo(views=33)
    with pytest.raises(ValueError, match="tilt"):
        studio.tilted_dictionary(1.1)
    with pytest.raises(ValueError, match="distinct"):
        studio.rival_pair_gap(np.eye(3), (0, 0))
    with pytest.raises(ValueError, match="probability"):
        studio.audit_rejections(1.1)


@pytest.mark.parametrize("tilt", [-1, 0, 1])
def test_transport_gains_come_from_unit_decoders_and_preserve_the_ranks(tilt):
    y = 5 + tilt
    a = np.array([[24, 7, 0, 0], [24, -7, 0, 0], [0, 0, 0, 25]]) / 25
    b = np.array([[24, 5, np.sqrt(24), 0], [23, y, np.sqrt(96 - y**2), 0], [0, 0, 0, -25]]) / 25
    np.testing.assert_allclose(np.linalg.norm(np.vstack([a, b]), axis=1), 1)
    gain = studio.transport_gains(tilt)
    np.testing.assert_allclose(625 * (a @ b.T - 0.8), gain)
    np.testing.assert_array_equal(np.argsort(-gain[:2, :2].ravel()), [0, 1, 2, 3])
    # The readout is fixed across all three fits.
    w = np.array([1, 0, 0, 1])
    np.testing.assert_allclose(a @ w, [0.96, 0.96, 1])
    np.testing.assert_allclose(b @ w, [0.96, 0.92, -1])


@pytest.mark.parametrize(
    ("tilt", "u", "plans"),
    [
        (-1, [87, 24, 0], {(0, 1, -1)}),
        (0, [87, 17, 0], {(0, 1, -1), (1, 0, -1)}),
        (1, [94, 17, 0], {(1, 0, -1)}),
    ],
)
def test_transport_certificate_and_all_integral_optima(tilt, u, plans):
    gain = studio.transport_gains(tilt)
    v = [24, 0, 0]
    assert np.all(np.add.outer(u, v) >= gain)
    found = studio.partial_matches(gain)
    assert len(found) == len(plans) and set(found) == plans
    for i, j, _ in plans:
        assert gain[0, i] + gain[1, j] == sum(u) + sum(v)


@pytest.mark.parametrize("tilt", [-1, 0, 1])
def test_transport_prices_bound_fractional_plans_and_balance_the_dummy_flows(tilt):
    gain = studio.transport_gains(tilt)
    u = np.array([87 + max(0, 7 * tilt), 17 + max(0, -7 * tilt), 0])
    v = np.array([24, 0, 0])
    cost = np.full((4, 4), 0.1)
    cost[:3, :3] = 1 - (gain + 500) / 625
    cost[-1, -1] = 0
    left, right = np.r_[0.1 - u / 625, 0], np.r_[0.1 - v / 625, 0]
    assert np.all(np.add.outer(left, right) <= cost + 1e-14)
    mass = [1, 1, 1, 3]
    for a in (0, 0.25, 0.5, 1):
        flow = np.array([[a, 1 - a, 0, 0], [1 - a, a, 0, 0], [0, 0, 0, 1], [0, 0, 1, 2]])
        np.testing.assert_allclose(flow.sum(axis=0), mass)
        np.testing.assert_allclose(flow.sum(axis=1), mass)
        savings = (flow[:3, :3] * gain).sum()
        assert savings == pytest.approx(128 + 7 * tilt * (1 - 2 * a))
        assert (flow * cost).sum() == pytest.approx(0.6 - savings / 625)
        optimal = tilt == 0 or a == (1 if tilt < 0 else 0)
        assert np.isclose((flow * cost).sum(), mass @ (left + right)) == optimal


def test_partial_matching_agrees_with_a_balanced_assignment_on_other_gains():
    # Three dummy copies per side. Different completions can give the same real matching.
    for gain in (
        np.array([[5, 6, 0], [-4, -4, 9], [0, -1, -1]]),
        np.array([[4, 3, 0], [3, -9, -8], [-7, -7, -5]]),
        -np.ones((3, 3), dtype=int),
        np.zeros((3, 3), dtype=int),
    ):
        full = np.pad(gain, ((0, 3), (0, 3)))
        values = {p: full[range(6), p].sum() for p in permutations(range(6))}
        best = max(values.values())
        expected = {
            tuple(j if j < 3 else -1 for j in p[:3]) for p, score in values.items() if score == best
        }
        got = studio.partial_matches(gain)
        assert len(got) == len(expected) and set(got) == expected


def test_deletion_uses_signed_effects_all_rows_and_all_candidate_mass():
    assert studio.deletion_check((0, 1, -1)) == pytest.approx((1, 0.08 / 8, 5 / 10))
    assert studio.deletion_check((1, 0, -1)) == pytest.approx((0, (4.72 + 4.8) / 8, 5 / 10))
    assert studio.deletion_check((-1, -1, 2)) == pytest.approx((1, 10 / 4, 5 / 10))
    assert studio.deletion_check((-1, 1, -1)) == pytest.approx((1, 0.08 / 4, 8 / 10))
    overlap, gap, missing = studio.deletion_check((-1, -1, -1))
    assert np.isnan(overlap) and np.isnan(gap) and missing == 1
    with pytest.raises(ValueError):
        studio.deletion_check((0, 0, 2))


def test_transport_rejects_bad_tilts_and_fractional_or_wrong_sized_gains():
    with pytest.raises(ValueError, match="tilt"):
        studio.transport_gains(2)
    for invalid in (np.eye(3), np.eye(4, dtype=int)):
        with pytest.raises(ValueError, match="integer"):
            studio.partial_matches(invalid)


def test_transient_gains_match_eigenvector_expansion_and_quadratic_formula():
    transition = np.array([[0.8, 0.6], [0.0, 0.6]])
    pulse, readout = np.array([0.6, 0.8]), np.array([1.0, 0.0])
    for k in (0, 1, 2, 3, 5, 50):
        a, b = 0.8**k, 0.6**k
        off = 3 * (a - b)
        trace = a**2 + b**2 + off**2
        gain = np.sqrt((trace + np.sqrt(trace**2 - 4 * (a * b) ** 2)) / 2)
        expected = max(a, np.hypot(off, b)), gain, np.hypot(a, off), 0.6 * a + 0.8 * off
        assert studio.transient_gains(transition, k, pulse, readout) == pytest.approx(expected)


def test_transient_pulse_flips_only_pass_three_with_coupling():
    rows = np.array(list(studio.transient_demo().values()))
    np.testing.assert_allclose(rows[:, 3], [-0.44, -0.08, 0.016, -0.0224])
    np.testing.assert_allclose(rows[:, 4], 0.8 ** np.arange(4))
    np.testing.assert_allclose(rows[:, 5], 0.6 * 0.8 ** np.arange(4) - 1.04)
    assert np.all(rows[1:, 0] < 1) and np.all(rows[1:, 1] > 1)
    assert rows[3, 2] < 1.04 < rows[2, 2] < 1.06
    assert all(row[3] < 0 for row in studio.transient_demo(lead=1.06).values())


def test_transient_trial_exposes_column_norm_in_place_of_largest_singular_value():
    trial = np.array([[0.3, 0.4], [0.0, 0.5]])
    pulse, readout = np.array([0.0, -1.0]), np.array([2.0, 0.0])
    # The squared singular values are the roots of z^2 - 0.5z + 0.0225.
    expected = [np.sqrt(0.41), np.sqrt(0.45), 1.0, -0.8]
    np.testing.assert_allclose(studio.transient_gains(trial, 1, pulse, readout), expected)


def test_transient_multiple_edits_win_and_the_peak_can_move_against_the_margin():
    power = np.array([[0.64, 0.84], [0, 0.36]])
    state = np.linalg.svd(power)[2][0]
    state *= np.sign(state[0])
    margin = power[0] / np.linalg.norm(power[0])
    mixed = np.ones(2) / np.sqrt(2)
    responses = []
    for pulse in (state, margin, mixed):
        rows = np.array(list(studio.transient_demo(pulse=pulse).values()))
        assert list(rows[:, 3] > 0) == [False, False, True, False]
        assert all(rows[:, 5] < 0)
        responses.append(rows[1:, 3])
    np.testing.assert_allclose(responses[2], [-0.05005, 0.00652, -0.05005], atol=5e-6)
    assert responses[0][1] == pytest.approx(0.01448, abs=5e-6)
    assert responses[1][1] == pytest.approx(0.01603, abs=5e-6)
    assert responses[1][1] > responses[2][1]
    peaks = [mid - max(start, end) for start, mid, end in responses]
    assert peaks[1] < peaks[2]
    np.testing.assert_allclose(peaks[1:], [0.03939, 0.05657], atol=5e-6)


def test_transient_readout_sign_and_units():
    transition = np.array([[0.8, 0.6], [0.0, 0.6]])
    pulse, readout = np.array([0.0, -1.0]), np.array([1.0, 2.0])
    scaled = np.diag([1.0, 3.0])
    inverse = np.linalg.inv(scaled)
    changed = scaled @ transition @ inverse
    assert np.linalg.norm(changed, 2) == pytest.approx(np.sqrt(0.72))
    *_, shift = studio.transient_gains(transition, 2, pulse, readout)
    assert shift == pytest.approx(-1.56)
    final = changed @ changed @ (scaled @ pulse)
    assert readout @ inverse @ final == pytest.approx(shift)
    np.testing.assert_allclose(inverse @ final, transition @ transition @ pulse)


def test_fixed_lengths_match_a_forward_recurrence_in_both_loops():
    guide = (Path(studio.__file__).parents[1] / "guides/math_studio.md").read_text(encoding="utf-8")
    section = guide.split('<a id="transient"></a>')[1].split('<a id="')[0]
    _, starter, solution = section.split("<details>")
    assert "np.sqrt(0.41)" in starter and "np.sqrt(0.45)" in starter
    rows = [line for line in solution.splitlines() if line.startswith("| Under $")]
    for row, coupling in zip(rows, (0.6, 0), strict=True):
        a, c = 0.6, 0.8
        lengths = []
        for _ in range(4):
            lengths.append(np.hypot(a, c))
            a, c = 0.8 * a + coupling * c, 0.6 * c
        assert list(map(float, row.split("|")[2:-1])) == pytest.approx(lengths, abs=5e-6)


def test_transient_rejects_negative_time_and_unmatched_edits():
    pulse = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="nonnegative"):
        studio.transient_gains(np.eye(2), -1, pulse, pulse)
    with pytest.raises(ValueError, match="unit"):
        studio.transient_gains(np.eye(2), 1, 2 * pulse, pulse)


@pytest.mark.parametrize(
    ("command", "prefix"),
    [("transport", ""), ("transient", "Pass ")],
)
def test_workshop_solution_tables_match_all_printed_rows(monkeypatch, capsys, command, prefix):
    guide = (Path(studio.__file__).parents[1] / "guides/math_studio.md").read_text(encoding="utf-8")
    section = guide.split(f'<a id="{command}"></a>')[1].split('<a id="')[0]
    prompt, tools, solution = section.split("<details>")
    assert "Make a prediction first" in prompt
    assert "raise NotImplementedError" in prompt + tools
    if command == "transport":
        assert "def partial_matches" in prompt
        assert "(0,0,5)" in tools and "(0,0,5)" not in prompt
    reveal = solution.split("</details>")[0].split("**Fixed edit lengths.**")[0]
    table = [line for line in reveal.splitlines() if line.startswith("|")][2:]
    monkeypatch.setattr(sys, "argv", ["math_studio", command])
    studio.main()
    printed = capsys.readouterr().out.strip().splitlines()[1:]
    for row, output in zip(table, printed, strict=True):
        name, *numbers = row.strip("|").split("|")
        label = prefix + name.strip()
        assert output.startswith(label + "  ")
        expected = [float(field.replace("−", "-")) for field in numbers]
        assert [float(x) for x in output[len(label) :].split(" / ")] == expected


def test_retention_bounds_contain_exactly_the_feasible_pairings():
    for n in range(1, 7):
        patterns = list(product((0, 1), repeat=n))
        for cap in (Fraction(0), Fraction(1, 2), Fraction(3, 5), Fraction(1)):
            cells = {}
            for c, p in product(patterns, repeat=2):
                both = sum(x * y for x, y in zip(c, p, strict=True))
                if sum(p) - both <= cap * (n - sum(c)):
                    cells.setdefault((sum(c), sum(p)), set()).add(both)
            for c, p in product(range(n + 1), repeat=2):
                if (c, p) in cells:
                    lo, hi = studio.retention_bounds(n, c, p, cap)
                    assert set(range(lo, hi + 1)) == cells[c, p]
                else:
                    with pytest.raises(ValueError):
                        studio.retention_bounds(n, c, p, cap)


def test_retention_rejects_bad_totals_and_handles_zero_misses():
    for n, c, p in [(1, 2, 0), (1, 0, 2), (1, -1, 1), (-1, 0, 0)]:
        with pytest.raises(ValueError):
            studio.retention_bounds(n, c, p)
    for cap in (Fraction(-1, 10), Fraction(11, 10)):
        with pytest.raises(ValueError):
            studio.retention_bounds(4, 3, 2, cap)
    assert studio.retention_bounds(5, 5, 4, Fraction(0)) == (4, 4)
    assert studio.retention_bounds(96, 0, 50) == (0, 0)


def test_retention_agrees_with_the_saved_w21_marginals_and_the_correct_slots():
    source = Path(studio.__file__).parents[1] / "blocks/B05/results/W21.json"
    saved = json.loads(source.read_text(encoding="utf-8"))
    hits = saved["right name is the most likely word"]
    assert saved["prompts"] == 96
    for (n, clean, patch), slot in zip(
        studio.W21_COUNTS, ("first name repeats", "second name repeats"), strict=True
    ):
        assert n == saved["prompts"] // 2
        assert clean == hits["before the damage"][slot]
        assert hits["damaged"][slot] == 0
        assert patch == hits["with the full patch"][slot]
    rows = studio.retention_demo()
    assert rows["Pooled"] == (16, 50)
    assert rows["First repeats"] == (0, 17)
    assert rows["Second repeats"] == (28, 33)
    assert rows["Combined"] == (28, 50)
    assert rows["Combined at 50%"] == (34, 50)
    assert rows["Combined at 58%"] == (32, 50)
    assert rows["Combined at 59%"] == (31, 50)
    assert rows["Damaged misses turned into hits"] == (50, 50)


def test_each_extreme_pairing_matches_the_counts_and_attains_its_bound():
    guide = (Path(studio.__file__).parents[1] / "guides/math_studio.md").read_text(encoding="utf-8")
    section = guide.split('<a id="retention"></a>')[1].split('<a id="')[0]
    prompt, tasks, solution = section.split("<details>")
    assert "Make a prediction first" in prompt and "raise NotImplementedError" in tasks
    assert "1100??" in tasks and "110011" not in prompt + tasks
    assert "$-3+b$" in tasks and "$h+b$" in tasks and "1<b" not in tasks
    assert "Predict" in tasks and "GPT-2" in tasks
    assert solution.index("110011") < solution.index("17 + 33 = 50") < solution.index("g.deal(")
    rows = [line for line in solution.splitlines() if line.startswith(("| Fewest", "| Most"))]
    for row, (endpoint, counts) in zip(rows, product((0, 1), studio.W21_COUNTS), strict=True):
        n, clean, patch = counts
        both, lost, new, neither = map(int, row.split("|")[3:-1])
        assert min(both, lost, new, neither) >= 0
        assert both + lost + new + neither == n
        assert (both + lost, both + new) == (clean, patch)
        assert both == studio.retention_bounds(*counts)[endpoint]
    for group, bounds in (("Pooled", (16, 50)), ("Combined", (28, 50))):
        rows = [line for line in solution.splitlines() if line.startswith(f"| {group} ")]
        for row, t in zip(rows, bounds, strict=True):
            assert list(map(int, row.split("|")[3:-1])) == [t, 62 - t, 50 - t, t - 16]


def test_retention_breakpoint_is_inclusive():
    threshold = studio.breakpoint_for_majority()
    assert threshold == Fraction(17, 29)
    assert studio.slot_bounds(threshold) == (31, 50)
    assert studio.slot_bounds(threshold - Fraction(1, 10000)) == (32, 50)
    assert studio.slot_bounds(Fraction(3, 5)) == (30, 50)
    assert studio.retention_bounds(96, 62, 50, Fraction(19, 34)) == (31, 50)
    with pytest.raises(ValueError, match="contradict"):
        studio.retention_bounds(6, 1, 4, Fraction(1, 2))


def test_the_toy_pooled_cap_hides_a_violation_in_the_missing_slot():
    c, d, p = studio.toy_hits()
    assert (c, d, p) == ("111100110000", "0" * 12, "110011110001")
    assert sum(x == y == "1" for x, y in zip(c, p, strict=True)) == 4
    missing = {i for i in range(6) if c[i] == "0"}
    assert missing == {4, 5}
    assert [p[i] for i in range(12) if i not in missing].count("1") == 5
    possibilities = ["1100" + x + y + p[6:] for x, y in product("01", repeat=2)]
    for (first, second), completion in zip(product((0, 2), repeat=2), possibilities, strict=True):
        assert studio.toy_hits((first, second)) == (c, d, completion)
    assert studio.toy_hits((1, 3)) == (c, d, possibilities[1])
    assert studio.toy_hits((1, 3.01))[1] != d
    allowed = [q for q in possibilities if q[4:6].count("1") <= 1]
    assert p not in allowed
    assert sum(x < y for x, y in zip(c, p, strict=True)) == 3
    rows = studio.retention_demo()
    assert {q.count("1") for q in possibilities} == {5, 6, 7}
    assert {q.count("1") for q in allowed} == {5, 6}
    assert rows["Toy hits before reveal"] == (5, 7)
    assert rows["Toy hits under 50% per slot"] == (5, 6)
    assert rows["Toy hits after reveal"] == (7, 7)


@pytest.mark.parametrize("command", ["transport", "transient", "retention"])
def test_answer_command_follows_the_first_task_panel_and_precedes_the_solution(command):
    guide = (Path(studio.__file__).parents[1] / "guides/math_studio.md").read_text(encoding="utf-8")
    section = guide.split(f'<a id="{command}"></a>')[1].split('<a id="')[0]
    run = f"uv run --offline --no-sync python -m research_track.labs.math_studio {command}"
    assert section.count(run) == 1
    assert section.index("Make a prediction first") < section.index("<details>")
    assert section.index("</details>") < section.index(run) < section.rindex("<details>")
