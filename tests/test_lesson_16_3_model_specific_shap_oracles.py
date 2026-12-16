"""16.3 TreeSHAP, DeepSHAP and Expected Gradients: the lesson's tests pass for the solutions, and wrong variants must fail them."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch as t

MODULE = "chapter16_shapley_attribution_baselines.exercises.part3_model_specific_shap"


@pytest.fixture(scope="module")
def solutions():
    return importlib.import_module(MODULE + ".solutions")


@pytest.fixture(scope="module")
def checks():
    return importlib.import_module(MODULE + ".tests")


def test_solutions_pass_every_lesson_test(solutions, checks):
    s, c = solutions, checks
    c.test_tree_path_game(s.tree_path_game)
    c.test_exact_shapley(s.exact_shapley)
    c.test_extend_path(s.extend_path)
    c.test_unwind_path(s.unwind_path)
    c.test_tree_shap(s.tree_shap)
    c.test_interventional_game(s.interventional_game)
    c.test_saabas(s.saabas)
    c.test_rescale_multipliers(s.rescale_multipliers, s.relu_slopes)
    c.test_background_deepshap(s.background_deepshap)
    c.test_deep_exact_shapley(s.deep_exact_shapley)
    c.test_interpolate_paths(s.interpolate_paths)
    c.test_expected_gradient_samples(s.expected_gradient_samples)
    c.test_expected_gradients(s.expected_gradients)
    c.test_ranked_replacement_curves(s.ranked_replacement_curves)
    c.test_reveal_cancel_groups(s.reveal_cancel_groups)


# ---- wrong variants: each must fail the lesson's own test --------------------------------------
def test_equal_branch_weights_fail_the_path_game(solutions, checks):
    """Averaging an absent feature's branches 50/50 instead of by cover is a different game."""

    def half_half(tree, x, masks):
        x = np.asarray(x, dtype=np.float32).astype(np.float64)

        def visit(node):
            left, right = tree["left"][node], tree["right"][node]
            if left == -1:
                return np.full((len(x), len(masks)), tree["value"][node])
            feature = tree["feature"][node]
            lv, rv = visit(left), visit(right)
            present = np.where((x[:, feature] <= tree["threshold"][node])[:, None], lv, rv)
            return np.where(np.asarray(masks, dtype=bool)[None, :, feature], present, 0.5 * lv + 0.5 * rv)

        return visit(0)

    with pytest.raises(Exception):
        checks.test_tree_path_game(half_half)


def test_uniform_weights_fail_exact_shapley(solutions, checks):
    """Banzhaf-style equal weights over coalitions break efficiency."""

    def banzhaf(values):
        values = np.asarray(values, dtype=float)
        d = int(np.log2(values.shape[-1]))
        phi = np.zeros((*values.shape[:-1], d))
        for j in range(d):
            absent = [s for s in range(2**d) if not s & (1 << j)]
            phi[..., j] = (values[..., [s | (1 << j) for s in absent]] - values[..., absent]).mean(-1)
        return phi

    with pytest.raises(Exception):
        checks.test_exact_shapley(banzhaf)


def test_missing_absent_factor_fails_extend_path(solutions, checks):
    def wrong(weights, zero, one):
        k = weights.shape[1] - 1
        out = np.zeros((len(weights), k + 2))
        for size in range(k + 1):
            out[:, size] += zero * weights[:, size]
            out[:, size + 1] += one * weights[:, size] * (size + 1) / (k + 2)
        return out

    with pytest.raises(Exception):
        checks.test_extend_path(wrong)


def test_dividing_by_a_zero_one_fraction_fails_unwind_path(solutions, checks):
    """Always solving from the present term divides by zero when the one fraction is 0."""

    def wrong(weights, zero, one):
        n = weights.shape[1] - 1
        result = np.zeros((len(weights), n))
        next_one = weights[:, n].copy()
        with np.errstate(all="ignore"):
            for size in range(n - 1, -1, -1):
                result[:, size] = next_one * (n + 1) / ((size + 1) * one)
                next_one = weights[:, size] - result[:, size] * zero * (n - size) / (n + 1)
        return result

    with pytest.raises(Exception):
        checks.test_unwind_path(wrong)


def test_ignoring_the_donor_fails_tree_shap(solutions, checks):
    with pytest.raises(Exception):
        checks.test_tree_shap(lambda tree, x, donor=None: solutions.tree_shap(tree, x))


def test_saabas_is_not_tree_shap(solutions, checks):
    with pytest.raises(Exception):
        checks.test_tree_shap(lambda tree, x, donor=None: solutions.saabas(tree, x)[1])


def test_prediction_at_the_mean_background_fails_the_interventional_game(solutions, checks):
    def wrong(predict, x, background, masks, chunk=8):
        mean = background.mean(0, keepdims=True)
        return solutions.interventional_game(predict, x, mean, masks)

    with pytest.raises(Exception):
        checks.test_interventional_game(wrong)


def test_zero_credits_fail_saabas(solutions, checks):
    with pytest.raises(Exception):
        checks.test_saabas(lambda tree, x: (solutions.saabas(tree, x)[0], np.zeros(np.asarray(x).shape)))


def test_gradient_slopes_instead_of_secants_fail_rescale(solutions, checks):
    """Rescale uses the secant (relu(z) - relu(ref)) / (z - ref); the gradient at x is a different rule."""

    def gradient_slopes(model, slopes):
        return solutions.rescale_multipliers(model, [(s > 0).to(s.dtype) for s in slopes])

    with pytest.raises(Exception):
        checks.test_rescale_multipliers(gradient_slopes, solutions.relu_slopes)


def test_one_mean_reference_fails_background_deepshap(solutions, checks):
    """Averaging the references first is one Rescale pass from the mean row: not complete against the mean prediction."""

    def wrong(model, x, background):
        return solutions.background_deepshap(model, x, background.mean(0, keepdim=True))

    with pytest.raises(Exception):
        checks.test_background_deepshap(wrong)


def test_mean_reference_fails_the_exact_network_reference(solutions, checks):
    def wrong(model, x, background):
        return solutions.deep_exact_shapley(model, x, background.mean(0, keepdim=True))

    with pytest.raises(Exception):
        checks.test_deep_exact_shapley(wrong)


def test_scaling_the_input_instead_of_the_difference_fails_interpolation(solutions, checks):
    def wrong(x, baseline, alpha, noise=None):
        points = baseline + alpha[..., None] * x
        return points if noise is None else points + noise

    with pytest.raises(Exception):
        checks.test_interpolate_paths(wrong)


def test_gradient_at_the_input_fails_the_samples(solutions, checks):
    """The gradient must be taken at the point on the path, not at x."""

    def wrong(model, x, baselines, alphas, noise=None):
        return solutions.expected_gradient_samples(model, x, baselines, t.ones_like(alphas), noise)

    with pytest.raises(Exception):
        checks.test_expected_gradient_samples(wrong)


def test_ignoring_noise_fails_expected_gradients(solutions, checks):
    with pytest.raises(Exception):
        checks.test_expected_gradients(lambda model, x, background, k, seed=0, noise_std=0.0: solutions.expected_gradients(model, x, background, k, seed))


def test_smallest_first_ordering_fails_the_replacement_curves(solutions, checks):
    def ascending(game, attributions):
        return solutions.ranked_replacement_curves(game, 1.0 / (np.abs(attributions) + 1e-9))

    with pytest.raises(Exception):
        checks.test_ranked_replacement_curves(ascending)


def test_signed_ordering_fails_the_replacement_curves(solutions, checks):
    with pytest.raises(Exception):
        checks.test_ranked_replacement_curves(lambda game, attributions: solutions.ranked_replacement_curves(game, attributions - attributions.min() + 1))


def test_secant_credit_fails_reveal_cancel(solutions, checks):
    """Rescale would credit the groups 2 and -1 here."""

    def rescale(activation, reference, positive, negative):
        total = positive + negative
        slope = (activation(reference + total) - activation(reference)) / total
        return slope * positive, slope * negative

    with pytest.raises(Exception):
        checks.test_reveal_cancel_groups(rescale)
