"""11.1 PCA, SVD and geometry controls: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded: native hooks run on a tiny fake model, and everything else on hand-worked fixtures,
scikit-learn and algebraic identities.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter11_representation_geometry.exercises.part1_pca_svd_geometry_controls"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def float32_default():
    previous = t.get_default_dtype()
    t.set_default_dtype(t.float32)
    yield
    t.set_default_dtype(previous)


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


def names(fn):
    return list(inspect.signature(fn).parameters)


ALL = [
    name for name in dir(importlib.import_module(PART + ".tests")) if name.startswith("test_") and callable(getattr(importlib.import_module(PART + ".tests"), name))
]


@pytest.mark.parametrize("test_name", ALL)
def test_every_section_test_passes_with_the_solutions(sol, tests_mod, test_name):
    test = getattr(tests_mod, test_name)
    test(*[getattr(sol, parameter) for parameter in names(test)])


# --- Wrong variants: each must fail the test of the function it breaks ---------------------------------------------


WRONG = [
    ("fit_pca", "test_pca_fits_only_training_and_preserves_total_variance", "mean = x.mean(0)", "mean = t.zeros_like(x.mean(0))"),
    ("fit_pca", "test_pca_fits_only_training_and_preserves_total_variance", "energy[:components] / energy.sum()", "energy[:components] / energy[:components].sum()"),
    ("fit_pca", "test_pca_fits_only_training_and_preserves_total_variance", "vh[:components].T", "u[:, :components]"),
    ("fit_ridge_coordinates", "test_ridge_has_unpenalized_intercept_and_known_shrinkage", "mean, bias = x.mean(0), targets.mean(0)", "mean, bias = x.mean(0), t.zeros_like(targets.mean(0))"),
    ("coordinate_r2", "test_ridge_has_unpenalized_intercept_and_known_shrinkage", "return 1 - (targets - predictions).square().sum() / denominator", "return 1 - ((targets - predictions).square().sum() / denominator).clamp(0, 1)"),
    ("angular_predictions", "test_angles_wrap_around_and_zero_abstains", ".remainder(period)", ".clamp(0, period - 1)"),
    ("angular_predictions", "test_angles_wrap_around_and_zero_abstains", "t.where(coordinates.square().sum(-1) > 0, prediction, -1)", "prediction"),
    ("center_template_grid", "test_template_centering_is_explicitly_transductive", "grid.mean(1, keepdim=True)", "grid.mean(0, keepdim=True)"),
    ("cyclic_distance_agreement", "test_calendar_order_null_is_distinct_from_class_identification", "t.pdist(class_points), t.pdist(target)", "t.pdist(class_points), t.pdist(class_points)"),
    ("cyclic_permutation_test", "test_calendar_order_null_is_distinct_from_class_identification", "probability = (1 + (null >= observed - 1e-7).sum()) / (1 + len(null))", "probability = (null >= observed - 1e-7).float().mean()"),
    ("knn_predictions", "test_calendar_order_null_is_distinct_from_class_identification", "argsort(dim=-1, stable=True)", "argsort(dim=-1, descending=True)"),
    ("neighborhood_scores", "test_neighborhood_ranks_match_independent_library_and_duality", "distances.fill_diagonal_(float(\"inf\"))", "distances.fill_diagonal_(0.0)"),
    ("neighborhood_scores", "test_neighborhood_ranks_match_independent_library_and_duality", "return 1 - factor * intrusion, 1 - factor * missing", "return 1 - factor * missing, 1 - factor * intrusion"),
    ("fit_procrustes", "test_procrustes_recovers_rotation_reflection_and_translation", "return source_mean, target_mean, u @ vh", "return source_mean, target_mean, vh.T @ u.T"),
    ("replace_coordinates", "test_minimum_norm_coordinate_edit_matches_constraint_solution", "t.linalg.pinv(weights) @ basis.T", "t.linalg.pinv(weights) @ basis.T * 0.5"),
    ("replace_coordinates", "test_minimum_norm_coordinate_edit_matches_constraint_solution", "return activations + correction", "return mean + correction"),
    ("replace_subspace", "test_donor_subspace_does_not_copy_complement", "return activations + (donor - activations) @ basis @ basis.T", "return donor"),
    ("mean_ablate_coordinates", "test_mean_ablation_and_literal_author_coordinates_answer_different_questions", "receiver = mean.expand(*target.shape[:-1], mean.shape[-1])", "receiver = t.zeros(*target.shape[:-1], mean.shape[-1])"),
    ("author_raw_circle_replacement", "test_mean_ablation_and_literal_author_coordinates_answer_different_questions", "- mean @ plane @ plane.T", ""),
    ("positions_from_spans", "test_token_offsets_do_not_assume_identical_prompt_lengths", "& attention_mask.bool()", ""),
    ("score_calendar_logits", "test_restricted_calendar_success_does_not_hide_full_vocabulary_failure", "\"desired_full_correct\": top.eq(desired_ids)", "\"desired_full_correct\": restricted.eq(desired_ids)"),
    ("intervention_success", "test_intervention_success", "calendar_logits.argmax(-1).eq(pairs.desired)", "calendar_logits.argmax(-1).eq(pairs.original)"),
    ("intervention_success", "test_intervention_success", "calendar_logits, top_ids = model(edited)", "calendar_logits, top_ids = model(pairs.receivers)"),
    ("intervention_success", "test_intervention_success", "top_ids.eq(pairs.calendar_ids[pairs.desired])", "calendar_logits.argmax(-1).eq(pairs.desired)"),
    ("intervention_success", "test_intervention_success", "float(calendar_logits.argmax(-1).eq(pairs.desired).float().mean())", "float(calendar_logits.argmax(-1).eq(pairs.desired)[calendar_logits.argmax(-1).eq(pairs.original)].float().mean())"),
]


@pytest.mark.parametrize("function, test_name, old, new", WRONG, ids=[f"{w[0]}-{i}" for i, w in enumerate(WRONG)])
def test_wrong_variants_fail(sol, tests_mod, function, test_name, old, new):
    test = getattr(tests_mod, test_name)
    wrong = variant(sol, function, old, new)
    arguments = [wrong if parameter == function else getattr(sol, parameter) for parameter in names(test)]
    assert fails(test, *arguments), f"a wrong {function} ({new!r}) passed {test_name}"


def test_forward_with_residual_replacement_wrong_variants_fail(sol, tests_mod):
    leaks = variant(sol, "forward_with_residual_replacement", "    finally:\n        handle.remove()", "    finally:\n        pass")
    assert fails(tests_mod.test_semantic_positions_respect_both_padding_sides_and_cleanup_hooks, leaks), "a hook that is never removed"
    same_index = variant(sol, "forward_with_residual_replacement", "modified[t.arange(len(hidden), device=hidden.device), positions] = replacement.to(hidden)", "modified[:, 1] = replacement.to(hidden)")
    assert fails(tests_mod.test_semantic_positions_respect_both_padding_sides_and_cleanup_hooks, same_index), "replacing the same index in every row"


def test_capture_residual_positions_wrong_variant_fails(sol, tests_mod):
    leaks = variant(sol, "capture_residual_positions", "        for handle in handles:\n            handle.remove()", "        pass")
    assert fails(tests_mod.test_native_capture_preserves_baseline_and_cleans_up_on_failure, leaks), "hooks left behind"


def test_make_tsne_lie_wrong_variants_fail(sol, tests_mod):
    swapped = variant(sol, "make_tsne_lie", "neighborhood_scores(noise, picture, 5)", "neighborhood_scores(picture, noise, 5)")
    assert fails(tests_mod.test_make_tsne_lie, swapped), "high and low swapped: trustworthiness scored as continuity"
    bottom = variant(sol, "make_tsne_lie", "pictures = {\"pca\": (noise - mean) @ basis}", "pictures = {\"pca\": (noise - mean) @ basis[:, ::-1].flip(1)[:, :1].expand(-1, 2)}")
    assert fails(tests_mod.test_make_tsne_lie, bottom), "a PCA picture that is not the top two components"


def test_forward_without_padding_check_fails(sol, tests_mod):
    unchecked = variant(sol, "forward_with_residual_replacement", "current = gather_token_positions(hidden, positions, encoded['attention_mask'])", "current = replacement")
    assert fails(tests_mod.test_semantic_positions_respect_both_padding_sides_and_cleanup_hooks, unchecked), "padding positions must be rejected"
