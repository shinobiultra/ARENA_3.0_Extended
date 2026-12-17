"""11.4 Concept erasure: tiny CPU oracles run against the lesson solutions."""
from __future__ import annotations

import importlib

import pytest

MODULE = "chapter11_representation_geometry.exercises.part4_concept_erasure"


@pytest.fixture(scope="module")
def methods():
    return importlib.import_module(MODULE + ".solutions")


ORACLES = [
    "test_centered_moments", "test_psd_support_and_rejection", "test_four_point_optimal_edit",
    "test_affine_mean_preservation_and_identity", "test_independent_kkt_optimality",
    "test_singular_covariance_and_randomized_invariants", "test_probe_removal_requires_refitting",
    "test_nonlinear_information_and_loss_boundary", "test_random_control_matches_each_edit_norm",
    "test_actual_vocabulary_outcome_metrics",
]


@pytest.mark.parametrize("oracle", ORACLES)
def test_generated_visible_methods_against_independent_cpu_oracles(methods, oracle):
    tests = importlib.import_module(MODULE + ".erasure_methods_tests")
    torch = importlib.import_module("torch")
    previous_dtype = torch.get_default_dtype()
    try:
        # The preserved native-hook oracle explicitly creates float32 model outputs.
        # Reproduce its historical float32 default even after another test changes it.
        torch.set_default_dtype(torch.float32)
        getattr(tests, oracle)(methods)
    finally:
        torch.set_default_dtype(previous_dtype)


def test_predeclared_splits_without_model_execution():
    tests = importlib.import_module(MODULE + ".erasure_methods_tests")
    tests.test_predeclared_data_splits()


# ---------------------------------------------------------------------------------------------------------
# Each taught method also has a deliberately wrong variant, which its lesson test must reject.
# ---------------------------------------------------------------------------------------------------------
from types import SimpleNamespace

import torch as t
import torch.nn.functional as F

@pytest.mark.parametrize("oracle", ["test_sequential_scrubbing", "test_shuffled_role_erasers"])
def test_bonus_solutions_pass(methods, oracle):
    tests = importlib.import_module(MODULE + ".erasure_methods_tests")
    getattr(tests, oracle)(methods)


def _namespace(methods, **replaced):
    return SimpleNamespace(**{**vars(methods), **replaced})


def _stats_sample_covariance(x, z):
    """Wrong: divides by n - 1, so the moments are not the population moments."""
    xc, zc = x - x.mean(0), z - z.mean(0)
    return dict(mean_x=x.mean(0), mean_z=z.mean(0), covariance=xc.T @ xc / (len(x) - 1),
                cross_covariance=xc.T @ zc / (len(x) - 1))


def _whitener_without_cutoff(covariance, rcond=None):
    """Wrong: inverts every eigenvalue, including the zero ones."""
    eigenvalues, vectors = t.linalg.eigh(covariance)
    roots = eigenvalues.clamp_min(0).sqrt()
    inverse = 1 / roots  # infinite where the variance is zero
    return dict(whiten=(vectors * inverse) @ vectors.T, unwhiten=(vectors * roots) @ vectors.T,
                rank=len(roots), eigenvalues=eigenvalues, threshold=0.0)


def _leace_without_whitening(m):
    def fit(x, z, **kwargs):
        """Wrong: orthogonal projection onto the cross-covariance span (no whitening)."""
        return m.fit_orthogonal_eraser(x, z) | dict(covariance_rank=x.shape[1])
    return fit


def _leace_swapped_factors(m):
    def fit(x, z, **kwargs):
        """Wrong: puts the whitening matrix on the left and the unwhitening matrix on the right."""
        stats = m.centered_statistics(x, z)
        geometry = m.psd_whitener(stats["covariance"])
        u, singular, _ = t.linalg.svd(geometry["whiten"] @ stats["cross_covariance"], full_matrices=False)
        basis = u[:, singular > 1e-10]
        return dict(mean=stats["mean_x"], left=geometry["whiten"] @ basis, right=basis.T @ geometry["unwhiten"],
                    rank=basis.shape[1], covariance_rank=geometry["rank"])
    return fit


def _orthogonal_probe_direction(x, z, svd_atol=1e-10):
    """Wrong: removes a fixed probe direction, not the cross-covariance span."""
    q = t.tensor([-1., 1.], dtype=x.dtype)[:, None] / 2 ** .5
    return dict(mean=x.mean(0), left=q, right=q.T, rank=1)


def _apply_without_mean(x, eraser):
    """Wrong: projects raw coordinates, forgetting the training mean."""
    return x - (x @ eraser["right"].T) @ eraser["left"].T


def _probe_in_standardized_coordinates(m):
    def fit(x, labels, **kwargs):
        """Wrong: leaves the coefficient in standardized coordinates and drops the mean shift."""
        probe = m.fit_binary_probe(x, labels, **kwargs)
        return dict(probe, coefficient=probe["coefficient"] * probe["training_scale"], intercept=probe["intercept"] * 0)
    return fit


def _matched_global_norm(m):
    def edit(x, mean, direction, target_eraser):
        """Wrong: one average norm for all rows instead of each row's own norm."""
        magnitude = (m.apply_eraser(x, target_eraser) - x).norm(dim=-1).mean()
        sign = t.where((x - mean) @ direction >= 0, 1., -1.)
        return x - (sign * magnitude)[:, None] * direction
    return edit


def _matched_target_direction(m):
    def edit(x, mean, direction, target_eraser):
        """Wrong: reuses the target eraser's own edit instead of a random direction."""
        return m.apply_eraser(x, target_eraser)
    return edit


def _compare_reversed_kl(m):
    def compare(logits, native_logits, targets):
        """Wrong: KL from the edited distribution to the native one."""
        out = m.compare_model_outputs(logits, native_logits, targets)
        log_p, log_q = logits.log_softmax(-1), native_logits.log_softmax(-1)
        return dict(out, kl_from_native=(log_p.exp() * (log_p - log_q)).sum(-1))
    return compare


def _compare_averaged(m):
    def compare(logits, native_logits, targets):
        """Wrong: averages over rows instead of returning one value per row."""
        return {key: value.double().mean() for key, value in m.compare_model_outputs(logits, native_logits, targets).items()}
    return compare


def _sequential_on_untouched(sites, z, incoming, **kwargs):
    """Wrong: every eraser is fitted on activations with no earlier edits applied."""
    from_methods = importlib.import_module(MODULE + ".solutions")
    return [from_methods.fit_leace(incoming(site, []), z, **kwargs) for site in sites]


def _shuffled_same_permutation(x, role_labels, n_draws, seed, **kwargs):
    """Wrong: reseeds inside the loop, so every draw uses the same permutation."""
    from_methods = importlib.import_module(MODULE + ".solutions")
    draws = []
    for _ in range(n_draws):
        generator = t.Generator().manual_seed(seed)
        shuffled = role_labels[t.randperm(len(role_labels), generator=generator)]
        draws.append(dict(eraser=from_methods.fit_leace(x, F.one_hot(shuffled, 2).to(x.dtype), **kwargs), labels=shuffled))
    return draws


def _shuffled_true_labels(x, role_labels, n_draws, seed, **kwargs):
    """Wrong: forgets to shuffle, so the 'null' erases the real role."""
    from_methods = importlib.import_module(MODULE + ".solutions")
    return [dict(eraser=from_methods.fit_leace(x, F.one_hot(role_labels, 2).to(x.dtype), **kwargs), labels=role_labels)
            for _ in range(n_draws)]


WRONG = [
    ("test_centered_moments", "sample-covariance", lambda m: dict(centered_statistics=_stats_sample_covariance)),
    ("test_psd_support_and_rejection", "no-cutoff", lambda m: dict(psd_whitener=_whitener_without_cutoff)),
    ("test_four_point_optimal_edit", "probe-direction", lambda m: dict(fit_orthogonal_eraser=_orthogonal_probe_direction)),
    ("test_four_point_optimal_edit", "no-whitening", lambda m: dict(fit_leace=_leace_without_whitening(m))),
    ("test_independent_kkt_optimality", "swapped-factors", lambda m: dict(fit_leace=_leace_swapped_factors(m))),
    ("test_affine_mean_preservation_and_identity", "no-mean", lambda m: dict(apply_eraser=_apply_without_mean)),
    ("test_probe_removal_requires_refitting", "standardized-coefficient", lambda m: dict(fit_binary_probe=_probe_in_standardized_coordinates(m))),
    ("test_random_control_matches_each_edit_norm", "global-norm", lambda m: dict(matched_random_edit=_matched_global_norm(m))),
    ("test_random_control_matches_each_edit_norm", "target-direction", lambda m: dict(matched_random_edit=_matched_target_direction(m))),
    ("test_actual_vocabulary_outcome_metrics", "reversed-kl", lambda m: dict(compare_model_outputs=_compare_reversed_kl(m))),
    ("test_actual_vocabulary_outcome_metrics", "averaged", lambda m: dict(compare_model_outputs=_compare_averaged(m))),
    ("test_sequential_scrubbing", "untouched-activations", lambda m: dict(fit_sequential_erasers=_sequential_on_untouched)),
    ("test_shuffled_role_erasers", "same-permutation", lambda m: dict(fit_shuffled_role_erasers=_shuffled_same_permutation)),
    ("test_shuffled_role_erasers", "true-labels", lambda m: dict(fit_shuffled_role_erasers=_shuffled_true_labels)),
]


@pytest.mark.parametrize("oracle,label,build", WRONG, ids=[f"{w[0][5:]}-{w[1]}" for w in WRONG])
def test_wrong_variant_fails(methods, oracle, label, build):
    tests = importlib.import_module(MODULE + ".erasure_methods_tests")
    previous = t.get_default_dtype()
    try:
        t.set_default_dtype(t.float32)
        with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError, TypeError, KeyError, AttributeError)):
            getattr(tests, oracle)(_namespace(methods, **build(methods)))
    finally:
        t.set_default_dtype(previous)


def test_standalone_script_creates_its_output_folder_before_writing():
    """`python solutions.py` writes figures into `assets_dir`, so the script must create it first (the notebook does)."""
    import ast
    from pathlib import Path

    path = Path(importlib.import_module(MODULE + ".solutions").__file__)
    source = path.read_text(encoding="utf-8")
    first_write_line = source[: source.index('assets_dir / "')].count("\n") + 1
    mkdirs = [node.lineno for node in ast.walk(ast.parse(source))
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "mkdir"
              and isinstance(node.func.value, ast.Name) and node.func.value.id == "assets_dir"]
    assert mkdirs and min(mkdirs) < first_write_line, "solutions.py writes to assets_dir before creating it"
