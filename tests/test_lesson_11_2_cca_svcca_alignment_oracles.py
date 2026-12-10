"""11.2 CCA, SVCCA and alignment: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded: the native hook runs on a tiny fake model, and everything else on known correlations,
library identities and hand-worked rows.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter11_representation_geometry.exercises.part2_cca_svcca_alignment"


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
    name
    for name in dir(importlib.import_module(PART + ".tests"))
    if name.startswith("test_") and callable(getattr(importlib.import_module(PART + ".tests"), name))
]


@pytest.mark.parametrize("test_name", ALL)
def test_every_section_test_passes_with_the_solutions(sol, tests_mod, test_name):
    test = getattr(tests_mod, test_name)
    test(*[getattr(sol, parameter) for parameter in names(test)])


# --- Wrong variants: each must fail the test of the function it breaks ---------------------------------------------

WHITEN = "test_whitening_covariance_rank_and_training_only_fit"
CUTOFF = "test_svcca_variance_cutoff_can_remove_a_low_variance_feature"
KNOWN = "test_canonical_correlations_match_known_oracle_under_affine_maps"
HELDOUT = "test_heldout_direction_is_fixed_and_negative_correlation_is_visible"
TRANSPORT = "test_canonical_transport_equals_exact_linear_map_and_zero_rank_noop"
RIDGE = "test_ridge_transport_matches_primal_oracle_and_unpenalized_intercept"
KL = "test_distribution_kl_uses_full_vocabulary_and_correct_orientation"
HOOK = "test_transport_hook_adds_the_mapped_difference_at_the_last_position"
RATE = "test_name_change_rate_uses_the_whole_vocabulary"
WP = "test_wasserstein_procrustes_recovers_a_hidden_rotation_and_pairing"

WRONG = [
    ("svd_whitener", WHITEN, "(len(x) - 1) ** 0.5 / singular[:retained]", "1 / singular[:retained]"),
    ("svd_whitener", WHITEN, "mean = x.mean(0)", "mean = t.zeros_like(x.mean(0))"),
    ("svd_whitener", WHITEN, "tolerance = max(x.shape) * t.finfo(x.dtype).eps * singular[0]", "tolerance = 0.9 * singular[0]"),
    ("svd_whitener", CUTOFF, "singular[:rank].square() / singular[:rank].square().sum()", "singular[:rank] / singular[:rank].sum()"),
    ("svd_whitener", CUTOFF, "    if max_rank is not None:\n        retained = min(retained, max_rank)\n", ""),
    ("fit_cca", KNOWN, "t.linalg.svd(qx.T @ qy / (len(x) - 1), full_matrices=False)", "t.linalg.svd(x.T @ y / (len(x) - 1), full_matrices=False)"),
    ("fit_cca", KNOWN, 'x_map = left["whitening"] @ u[:, :count]', 'x_map = left["whitening"][:, :count]'),
    ("heldout_correlations", HELDOUT, '@ fit["y_map"])', '@ fit["y_map"]).abs()'),
    ("paired_column_correlations", HELDOUT, "t.full_like(denominator, t.nan)", "t.zeros_like(denominator)"),
    ("fit_procrustes", "test_procrustes_preserves_lengths_and_cannot_undo_anisotropic_scaling", '"rotation": u @ vh', '"rotation": vh.T @ u.T'),
    ("cca_difference_transport", TRANSPORT, '* fit["correlations"][:count]', ""),
    ("cca_difference_transport", TRANSPORT, 'fit["x_map"][:, :count]', 'fit["x_map"]'),
    ("fit_ridge_transport", RIDGE, "my = y.mean(0)", "my = t.zeros_like(y.mean(0))"),
    ("fit_ridge_transport", RIDGE, "ridge * t.eye(", "0 * t.eye("),
    ("distribution_kl", KL, "(logp.exp() * (logp - logq)).sum(-1)", "(logq.exp() * (logq - logp)).sum(-1)"),
    ("distribution_kl", KL, "logp = target_logits.log_softmax(-1)", "logp = target_logits"),
    ("transport_hook", HOOK, "changed[:, -1] += edit.to(changed)", "changed[:, -1] = edit.to(changed)"),
    ("transport_hook", HOOK, "changed[:, -1] += edit.to(changed)", "changed[:, 0] += edit.to(changed)"),
    ("transport_hook", HOOK, "changed[:, -1] += edit.to(changed)", "changed += edit.to(changed)[:, None]"),
    ("transport_hook", HOOK, "changed = args[0].clone()", "changed = args[0]"),
    ("transport_hook", HOOK, "edit = delta @ mapping", "edit = delta @ mapping.T"),
    ("name_change_rate", RATE, "logits.argmax(-1).eq(name_ids.to(logits.device)).float().mean()", "logits.topk(3, -1).indices.eq(name_ids[:, None]).any(-1).float().mean()"),
    ("name_change_rate", RATE, "logits.argmax(-1).eq(name_ids.to(logits.device)).float().mean()", "(logits.gather(1, name_ids[:, None]).squeeze(1) > logits.mean(-1)).float().mean()"),
    ("match_rows", WP, "rows, columns = linear_sum_assignment(t.cdist(a, b).pow(2).cpu().numpy())\n    return t.as_tensor(columns[np.argsort(rows)])", "return t.cdist(a, b).argmin(1)"),
    ("wasserstein_procrustes", WP, "matched = match_rows(x @ rotation, y)", "matched = t.arange(len(x))"),
    ("retrieval_accuracy", WP, "argmin(1) == true_match", "argmin(1) == t.arange(len(x))"),
]


@pytest.mark.parametrize("function, test_name, old, new", WRONG, ids=[f"{w[0]}-{i}" for i, w in enumerate(WRONG)])
def test_wrong_variants_fail(sol, tests_mod, function, test_name, old, new):
    test = getattr(tests_mod, test_name)
    wrong = variant(sol, function, old, new)
    arguments = [wrong if parameter == function else getattr(sol, parameter) for parameter in names(test)]
    assert fails(test, *arguments), f"a wrong {function} ({new!r}) passed {test_name}"
