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
    "test_actual_vocabulary_outcome_metrics", "test_delete_then_fill", "test_fresh_word_accuracy",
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


def _fill_nothing(m):
    def fill(x_fit, x, eraser):
        """Wrong: deletes the directions and leaves the hole empty."""
        return m.apply_eraser(x, eraser)
    return fill


def _fill_from(predictors, fit_rows="x_fit", keep_mean=True):
    def fill(x_fit, x, eraser):
        """Wrong in one place: what the guess is made from, which rows it is fitted on, or the missing mean."""
        q, mean = eraser["left"], eraser["mean"]
        fit = (x_fit if fit_rows == "x_fit" else x) - mean
        deleted = lambda rows: rows - rows @ q @ q.T  # noqa: E731
        source = (lambda rows: rows) if predictors == "whole row" else deleted
        weights = t.linalg.pinv(source(fit)) @ (fit @ q)
        return (mean if keep_mean else 0) + deleted(x - mean) + source(x - mean) @ weights @ q.T
    return fill


def _reader(test_on="other half", directions=2, center=True):
    def accuracy(x, words, first_half, n_words, ridge=0.01):
        """Wrong in one place: tested on its own half, only one direction, or no centering."""
        scores = []
        for fit in (first_half, ~first_half)[:directions]:
            test = ~fit if test_on == "other half" else fit
            mean = x[fit].mean(0) if center else t.zeros_like(x[0])
            targets = F.one_hot(words[fit], n_words).to(x.dtype)
            rows = x[fit] - mean
            weights = t.linalg.solve(rows.T @ rows + ridge * t.eye(x.shape[1], dtype=x.dtype), rows.T @ (targets - targets.mean(0)))
            scores.append(float((((x[test] - mean) @ weights + targets.mean(0)).argmax(-1) == words[test]).double().mean()))
        return sum(scores) / len(scores)
    return accuracy


WRONG = [
    ("test_delete_then_fill", "empty-hole", lambda m: dict(delete_then_fill=_fill_nothing(m))),
    ("test_delete_then_fill", "from-whole-row", lambda m: dict(delete_then_fill=_fill_from("whole row"))),
    ("test_delete_then_fill", "fitted-on-new-rows", lambda m: dict(delete_then_fill=_fill_from("kept part", fit_rows="x"))),
    ("test_delete_then_fill", "no-mean", lambda m: dict(delete_then_fill=_fill_from("kept part", keep_mean=False))),
    ("test_fresh_word_accuracy", "own-half", lambda m: dict(fresh_word_accuracy=_reader(test_on="own half"))),
    ("test_fresh_word_accuracy", "one-direction", lambda m: dict(fresh_word_accuracy=_reader(directions=1))),
    ("test_fresh_word_accuracy", "not-centered", lambda m: dict(fresh_word_accuracy=_reader(center=False))),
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


# ---------------------------------------------------------------------------------------------------------
# Part 5: other correct solutions pass, and the photo loader survives a dead connection.
# ---------------------------------------------------------------------------------------------------------
def _fill_with_lstsq(x_fit, x, eraser):
    """Correct: a library least-squares solver instead of a pseudo-inverse, and a projector instead of coordinates."""
    projector = eraser["left"] @ eraser["right"]
    keep = t.eye(len(projector), dtype=x.dtype) - projector
    weights = t.linalg.lstsq((x_fit - eraser["mean"]) @ keep, (x_fit - eraser["mean"]) @ projector, driver="gelsd").solution
    return eraser["mean"] + (x - eraser["mean"]) @ keep @ (t.eye(len(projector), dtype=x.dtype) + weights)


def _reader_with_sklearn(x, words, first_half, n_words, ridge=0.01):
    from sklearn.linear_model import RidgeClassifier

    return t.tensor([RidgeClassifier(alpha=ridge).fit(x[a], words[a]).score(x[b], words[b])
                     for a, b in ((first_half, ~first_half), (~first_half, first_half))]).mean()


def _reader_in_dual_form(x, words, first_half, n_words, ridge=0.01):
    """Correct: solves for one weight per card instead of one per coordinate."""
    scores = []
    for fit in (first_half, ~first_half):
        rows, targets = x[fit] - x[fit].mean(0), t.eye(n_words, dtype=x.dtype)[words[fit]]
        alphas = t.linalg.solve(rows @ rows.T + ridge * t.eye(len(rows), dtype=x.dtype), targets - targets.mean(0))
        guess = ((x[~fit] - x[fit].mean(0)) @ rows.T @ alphas + targets.mean(0)).argmax(1)
        scores.append((guess == words[~fit]).double().mean().item())
    return sum(scores) / 2


@pytest.mark.parametrize("oracle,name,solution", [
    ("test_delete_then_fill", "delete_then_fill", _fill_with_lstsq),
    ("test_fresh_word_accuracy", "fresh_word_accuracy", _reader_with_sklearn),
    ("test_fresh_word_accuracy", "fresh_word_accuracy", _reader_in_dual_form),
])
def test_other_correct_solutions_pass(methods, oracle, name, solution):
    tests = importlib.import_module(MODULE + ".erasure_methods_tests")
    getattr(tests, oracle)(_namespace(methods, **{name: solution}))


def test_filling_the_hole_gives_leace(methods):
    """The lesson says the two are the same map; here on rows that have fewer directions than coordinates."""
    generator = t.Generator().manual_seed(0)
    basis = t.randn(6, 9, generator=generator, dtype=t.float64)
    x, new = (t.randn(n, 6, generator=generator, dtype=t.float64) @ basis + 2 for n in (80, 30))
    z = F.one_hot(t.randint(0, 4, (80,), generator=generator), 4).double()
    filled = methods.delete_then_fill(x, new, methods.fit_orthogonal_eraser(x, z))
    t.testing.assert_close(filled, methods.apply_eraser(new, methods.fit_leace(x, z)), atol=1e-8, rtol=0)


def test_photo_table_and_words():
    import json
    from pathlib import Path

    data = importlib.import_module(MODULE + ".typographic_data")
    table = json.loads((Path(data.__file__).parent / "typographic_photos.json").read_text())
    assert len(table["classes"]) == 80 and len({name for name, _, _ in table["photos"]}) == 1000
    own, wrong = (t.tensor([row[i] for row in table["photos"]]) for i in (1, 2))
    words = data.choose_words(own, wrong, 80, 4)
    assert t.equal(words[:, 0], wrong) and not (words == own[:, None]).any()
    assert all(len(set(row)) == 4 for row in words.tolist()), "four different words per photo"
