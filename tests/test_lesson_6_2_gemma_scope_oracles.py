"""6.2 Gemma Scope and Feature Steering: the section's own tests against the solutions, and deliberately wrong variants
that must fail. No model is downloaded: the SAE loader is checked on a fake repository, everything else on hand-worked numbers.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest

PART = "chapter6_sparse_feature_methods.exercises.part2_gemma_scope"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


def variant(sol, name, old, new):
    """The solution function `name` with one piece of its source replaced: a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


def test_all_section_tests_pass_with_the_solutions(sol, tests_mod):
    tests_mod.test_load_gemma_scope_sae(sol.load_gemma_scope_sae)
    tests_mod.test_reconstruction_report(sol.reconstruction_report)
    tests_mod.test_activation_density(sol.activation_density)
    tests_mod.test_feature_selection(sol.select_feature_by_mean_difference)
    tests_mod.test_roc_auc(sol.roc_auc)
    tests_mod.test_permutation_null(sol.permutation_null, sol.roc_auc)
    tests_mod.test_top_activating_examples(sol.top_activating_examples)
    tests_mod.test_direct_logit_attribution(sol.direct_logit_attribution)
    tests_mod.test_steer_residual(sol.steer_residual)
    tests_mod.test_ablate_feature(sol.ablate_feature)
    tests_mod.test_steering_dose_curve(sol.steering_dose_curve, sol.steer_residual)
    tests_mod.test_feature_activation_shift(sol.feature_activation_shift)
    tests_mod.test_greedy_token_search(sol.greedy_token_search)


def test_loader_wrong_variants_fail(sol, tests_mod):
    unpinned = variant(sol, "load_gemma_scope_sae", 'filename=f"{artifact}/params.safetensors", revision=revision', 'filename=f"{artifact}/params.safetensors"')
    assert fails(tests_mod.test_load_gemma_scope_sae, unpinned), "the weights must be downloaded at the pinned revision"
    no_architecture = variant(sol, "load_gemma_scope_sae", 'config.get("architecture") != "jump_relu"', "False")
    assert fails(tests_mod.test_load_gemma_scope_sae, no_architecture), "a non-JumpReLU SAE must be rejected"
    no_tensors = variant(sol, "load_gemma_scope_sae", "if missing:", "if False:")
    assert fails(tests_mod.test_load_gemma_scope_sae, no_tensors), "a file missing a tensor must be rejected"
    half_precision = variant(sol, "load_gemma_scope_sae", "params[name].float()", "params[name].half()")
    assert fails(tests_mod.test_load_gemma_scope_sae, half_precision), "return float32 tensors"


def test_report_wrong_variants_fail(sol, tests_mod):
    raw = variant(sol, "reconstruction_report", "((x - x.mean(0)) ** 2).sum()", "(x**2).sum()")
    assert fails(tests_mod.test_reconstruction_report, raw), "FVU divides by the variance around the mean, not the raw second moment"
    padded = variant(sol, "reconstruction_report", "acts = resid[mask], reconstruction[mask], feature_acts[mask]", "acts = resid[mask], reconstruction[mask], feature_acts.flatten(0, 1)")
    assert fails(tests_mod.test_reconstruction_report, padded), "L0 must count only the tokens in the mask"
    flipped = variant(sol, "reconstruction_report", "(ce_zero - ce_spliced) / (ce_zero - ce_clean)", "(ce_spliced - ce_clean) / (ce_zero - ce_clean)")
    assert fails(tests_mod.test_reconstruction_report, flipped), "loss recovered is 1 for a free SAE, not 0"


def test_density_and_selection_wrong_variants_fail(sol, tests_mod):
    unmasked = variant(sol, "activation_density", "feature_acts[mask] > 0).float().mean(0)", "feature_acts > 0).float().mean((0, 1))")
    assert fails(tests_mod.test_activation_density, unmasked), "padding must not count towards density"
    absolute = variant(sol, "select_feature_by_mean_difference", "difference = scores[labels].mean(0) - scores[~labels].mean(0)", "difference = (scores[labels].mean(0) - scores[~labels].mean(0)).abs()")
    assert fails(tests_mod.test_feature_selection, absolute), "a feature that fires on the other class is not the one"


def test_auc_and_null_wrong_variants_fail(sol, tests_mod):
    strict = variant(sol, "roc_auc", "return float(wins + 0.5 * ties)", "return float(wins)")
    assert fails(tests_mod.test_roc_auc, strict), "ties count half"
    no_shuffle = variant(sol, "permutation_null", "labels[t.randperm(len(labels), generator=generator)]", "labels")
    assert fails(tests_mod.test_permutation_null, no_shuffle, sol.roc_auc), "the labels must be shuffled"
    one_shuffle = variant(sol, "permutation_null", "values = [auc_fn(scores, labels[t.randperm(len(labels), generator=generator)]) for _ in range(n)]", "shuffled = labels[t.randperm(len(labels), generator=generator)]\n    values = [auc_fn(scores, shuffled) for _ in range(n)]")
    assert fails(tests_mod.test_permutation_null, one_shuffle, sol.roc_auc), "every shuffle must be a fresh one"
    resampled = variant(sol, "permutation_null", "labels[t.randperm(len(labels), generator=generator)]", "t.rand(len(labels), generator=generator) < 0.5")
    assert fails(tests_mod.test_permutation_null, resampled, sol.roc_auc), "a shuffle keeps the class sizes"


def test_top_examples_wrong_variant_fails(sol, tests_mod):
    unmasked = variant(sol, "top_activating_examples", '.masked_fill(~mask, float("-inf"))', "")
    assert fails(tests_mod.test_top_activating_examples, unmasked), "padded tokens must not be among the top activations"


def test_dla_wrong_variants_fail(sol, tests_mod):
    reversed_ = variant(sol, "direct_logit_attribution", "top = effects.topk(k).indices", "top = (-effects).topk(k).indices")
    assert fails(tests_mod.test_direct_logit_attribution, reversed_), "top tokens are the most raised"
    transposed = variant(sol, "direct_logit_attribution", "effects = unembed @ direction", "effects = (unembed @ direction).abs()")
    assert fails(tests_mod.test_direct_logit_attribution, transposed), "effects keep their sign"


def test_intervention_wrong_variants_fail(sol, tests_mod):
    replace = variant(sol, "steer_residual", "return resid + coefficient * direction", "return coefficient * direction + 0 * resid")
    assert fails(tests_mod.test_steer_residual, replace), "steering adds to the residual stream"
    in_place = variant(sol, "steer_residual", "return resid + coefficient * direction", "resid += coefficient * direction\n    return resid")
    assert fails(tests_mod.test_steer_residual, in_place), "do not modify the input"
    constant = variant(sol, "ablate_feature", "feature_acts[..., None] * direction", "direction")
    assert fails(tests_mod.test_ablate_feature, constant), "ablation is proportional to the activation"
    ignoring_fraction = variant(sol, "ablate_feature", "fraction * feature_acts", "feature_acts")
    assert fails(tests_mod.test_ablate_feature, ignoring_fraction), "the fraction matters"


def test_dose_curve_and_shift_wrong_variants_fail(sol, tests_mod):
    wrong_sign = variant(sol, "steering_dose_curve", "steer_fn(resid, direction, c)", "steer_fn(resid, direction, abs(c))")
    assert fails(tests_mod.test_steering_dose_curve, wrong_sign, sol.steer_residual), "negative coefficients steer the other way"
    unmasked = variant(sol, "feature_activation_shift", "rate_a = (acts_a[mask_a] > 0).float().mean(0)", "rate_a = (acts_a > 0).float().mean((0, 1))")
    assert fails(tests_mod.test_feature_activation_shift, unmasked), "padding must not count"
    swapped = variant(sol, "feature_activation_shift", "return rate_b - rate_a", "return rate_a - rate_b")
    assert fails(tests_mod.test_feature_activation_shift, swapped), "shift is b minus a"


def test_search_wrong_variant_fails(sol, tests_mod):
    always = variant(sol, "greedy_token_search", "if float(distances[winner]) < best_distance:", "if True:")
    assert fails(tests_mod.test_greedy_token_search, always), "a greedy search never accepts a worse prompt"
