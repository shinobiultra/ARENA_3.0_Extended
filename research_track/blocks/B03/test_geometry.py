"""Independent controls and changed-input checks for the geometry experiment."""

import numpy as np
import pytest

from research_track.blocks.B03 import geometry


@pytest.fixture(scope="module")
def observed():
    return geometry.experiment(seed=3, shift=2.6, edit=10)


def test_common_draws_hold_theoretical_marginals_while_changing_overlap():
    draws = np.full((16, 9), 0.5)
    draws[:, 0] = (np.arange(16) + 0.5) / 16
    for joint, rows_both in [(0.0, 0), (0.0625, 1), (0.25, 4)]:
        features = geometry.catalog(draws, joint)
        np.testing.assert_array_equal(np.count_nonzero(features[:, :2], axis=0), [4, 4])
        assert np.all(features[:, 2:] == 0)
        assert np.all(features[:, :2] > 0, axis=1).sum() == rows_both


def test_tied_update_matches_central_difference():
    features = geometry.catalog(np.random.default_rng(42).random((20, 9)), 0.0625)
    costs = np.array([1.0, 4.0, 1.0, 1.0, 1.0])
    before, initial_bias = geometry.fit_dictionary(features, costs, 3, steps=0)
    after, after_bias = geometry.fit_dictionary(features, costs, 3, steps=1)

    def loss(w, bias):
        raw = features @ w.T @ w + bias
        return float(np.mean(np.sum((np.clip(raw, 0, None) - features) ** 2 * costs, axis=1)))

    epsilon = 1e-6
    numerical = np.zeros_like(before)
    for index in np.ndindex(before.shape):
        delta = np.zeros_like(before)
        delta[index] = epsilon
        numerical[index] = (
            loss(before + delta, initial_bias) - loss(before - delta, initial_bias)
        ) / (2 * epsilon)
    np.testing.assert_allclose((before - after) / 0.08, numerical, atol=1e-7)
    assert loss(after, after_bias) < loss(before, initial_bias)


def test_top_one_pruning_keeps_signed_largest_magnitude_per_row():
    rows = np.array([[-8.0, 3.0, 2.0], [1.0, 5.0, -2.0], [-4.0, 4.0, 1.0], [0, 0, 0]])
    original = rows.copy()
    kept = geometry.prune_top_coordinate(rows)
    np.testing.assert_array_equal(kept, [[-8, 0, 0], [0, 5, 0], [-4, 0, 0], [0, 0, 0]])
    np.testing.assert_array_equal(rows, original)


def test_dense_symmetry_and_signed_permutation_control(observed):
    original, rotated, permuted = (
        observed["W11"][name] for name in ("original", "rotation_45", "signed_permutation")
    )
    assert rotated["dense_max_change"] < 1e-12
    assert permuted["dense_cost"] == pytest.approx(original["dense_cost"], abs=1e-12)
    assert rotated["top1_max_change"] > 0.5
    assert permuted["top1_max_change"] == 0
    assert rotated["hidden_relu_change"] > 0.5


def test_heldout_overlap_breaks_frozen_antipodes_and_retraining_changes_geometry(observed):
    exclusive, independent, coupled = observed["W12"]["second_feature_cost_4"]
    assert exclusive["validation_joint_rows"] == 0 < independent["validation_joint_rows"]
    assert exclusive["opposite_pair_cost"] == 0 < coupled["opposite_pair_cost"]
    assert coupled["frozen_exclusive_total_cost"] > coupled["learned_total_cost"]
    assert coupled["separate_pair_cost"] == 0
    assert exclusive["learned_pair_cosine"] < -0.95
    assert coupled["learned_pair_cosine"] > 0.95
    assert (
        independent["learned_pair_cosine"]
        > observed["W12"]["all_costs_1"][1]["learned_pair_cosine"]
    )


def test_more_lookup_coordinates_transfer_to_views_but_not_to_families(observed):
    narrow, _, wide = observed["W13"]
    assert narrow["rows"] == wide["rows"] == {"train": 128, "new_view": 128, "new_family": 128}
    assert wide["mse"]["new_view"] < narrow["mse"]["new_view"]
    assert wide["mse"]["new_family"] > narrow["mse"]["new_family"]
    assert wide["largest_curvature"] > narrow["largest_curvature"]


def test_unit_lookup_controls_the_scale_without_changing_the_split(observed):
    scaled, unit = observed["W13"], observed["W13_unit_lookup"]
    assert scaled[0] == unit[0]
    assert [(row["width"], row["rows"]) for row in scaled] == [
        (row["width"], row["rows"]) for row in unit
    ]
    assert unit[2]["mse"]["new_family"] == pytest.approx(0.2420, abs=5e-5)
    assert unit[2]["mse"]["new_family"] < scaled[2]["mse"]["new_family"]
    assert unit[2]["largest_curvature"] < scaled[2]["largest_curvature"]


def test_recentering_changes_only_the_threshold_under_an_additive_shift(observed):
    panels = observed["W14"]["transfer"]
    assert [row["one_axis_correct"] for row in panels.values()] == [48, 24, 24, 24]
    assert [row["one_axis_recentered_correct"] for row in panels.values()] == [48] * 4
    gaps = [row["one_axis_class_gap"] for row in panels.values()]
    assert min(gaps) > 0
    np.testing.assert_allclose(gaps, gaps[0], atol=1e-12)


def test_fact_edit_has_matched_norm_but_different_readout_effect(observed):
    panel = observed["W14"]["transfer"]["both_shifted"]
    assert panel["one_axis_correct"] == 24 < panel["population_correct"] == 48
    changed = observed["W14"]["intervention"]
    base = changed["unchanged"]
    fact = changed["remove_fact_projection"]
    control = changed["equal_norm_template_edit"]
    assert abs(fact["mean_signed_fact_margin"]) < 0.01
    assert control["mean_signed_fact_margin"] == pytest.approx(
        base["mean_signed_fact_margin"], abs=0.01
    )
    assert fact["mean_template_readout"] == pytest.approx(base["mean_template_readout"])
    assert control["mean_template_readout"] < base["mean_template_readout"]


def test_ring_edit_transfers_signed_directions_and_matched_radial_control(observed):
    report = observed["W15"]
    assert report["development_degrees"] != report["heldout_degrees"]
    edits = report["edits"]
    forward = edits["forward"]
    assert forward["global_degree_change"] == pytest.approx(-22.1862, abs=1e-4)
    assert forward["global_0_to_360_degree_change"] == pytest.approx(22.1862, abs=1e-4)
    assert forward["local_degree_change"] > 0
    assert forward["fitted_circular_degree_change"] == pytest.approx(10)
    assert edits["backward"]["fitted_circular_degree_change"] == pytest.approx(-10)
    assert edits["radial"]["fitted_circular_degree_change"] == pytest.approx(0, abs=1e-12)
    assert forward["circular_degree_change"] == pytest.approx(10)
    assert edits["backward"]["circular_degree_change"] == pytest.approx(-10)
    for name in ("backward", "radial"):
        assert edits[name]["activation_distance"] == pytest.approx(forward["activation_distance"])
    assert edits["radial"]["circular_degree_change"] == pytest.approx(0, abs=1e-12)
    assert geometry.ring_change(*geometry.ring(np.array([175, -175]))) == pytest.approx(10)


def test_circular_fit_accepts_equivalent_targets_and_decodes_crossing_the_seam():
    angles = np.array([-180, -90, 0, 90])
    transform = np.array([[0, -2], [2, 0]])
    bias = np.array([3, -2])
    states = geometry.ring(angles) @ transform + bias
    signed = geometry.fit_circular_angle(states, angles)
    shifted = geometry.fit_circular_angle(states, angles + 360 * np.array([3, -7, 8, 2]))
    np.testing.assert_allclose(signed, shifted, atol=1e-12)

    start, end = geometry.ring(np.array([175, -175])) @ transform + bias
    assert geometry.circular_readout_change(start, end, signed) == pytest.approx(10)
    assert geometry.circular_readout_change(end, start, signed) == pytest.approx(-10)
