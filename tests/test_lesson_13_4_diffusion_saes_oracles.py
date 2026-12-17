"""13.4 Sparse Autoencoders for Diffusion Models: the section's tests against the solutions, and wrong variants that must fail.

No model is downloaded and no GPU is used: the hooks run on a toy block, the sparse autoencoder is checked against its definition,
and the feature readers against hand-worked fixtures.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter13_image_generation_interpretability.exercises.part4_diffusion_saes"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def seeded():
    t.manual_seed(0)


def variant(sol, name, old, new):
    """The solution function or class `name` with one piece of its source replaced: a deliberately wrong version."""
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
    tests_mod.test_record_block_hook(sol.record_block_hook)
    tests_mod.test_sample_positions(sol.sample_positions)
    tests_mod.test_residual_preserving_patch(sol.residual_preserving_patch)
    tests_mod.test_topk_sae(sol.TopKSAE)
    tests_mod.test_sae_metrics(sol.reconstruction_mse, sol.explained_variance, sol.active_features)
    tests_mod.test_top_patches(sol.top_patches)
    tests_mod.test_steer_feature_hook(sol.steer_feature_hook)
    tests_mod.test_reconstruct_hook(sol.reconstruct_hook)
    tests_mod.test_zero_shot_probs(sol.zero_shot_probs, sol.expected_value)
    tests_mod.test_feature_attribute_correlation(sol.feature_attribute_correlation)


# --- Wrong variants: each must fail the test of the function it breaks --------------------------------------------


def test_record_block_hook_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "record_block_hook", old, new)  # noqa: E731
    assert fails(tests_mod.test_record_block_hook, bad(".detach().clone()", "")), "stores a live reference, not a copy"
    assert fails(tests_mod.test_record_block_hook, bad("output[0] if isinstance(output, tuple) else output", "output")), "ignores tuple outputs"
    assert fails(tests_mod.test_record_block_hook, bad("output[0] if isinstance(output, tuple) else output", "inputs[0]")), "stores the input"


def test_sample_positions_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "sample_positions", old, new)  # noqa: E731
    assert fails(tests_mod.test_sample_positions, bad("t.randperm(positions, generator=g)[:per_image]", "t.randint(0, N, (per_image,), generator=g)")), "with replacement"
    assert fails(tests_mod.test_sample_positions, bad("t.randperm(positions, generator=g)[:per_image]", "t.arange(per_image)")), "always the first positions"


def test_residual_preserving_patch_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "residual_preserving_patch", old, new)  # noqa: E731
    assert fails(tests_mod.test_residual_preserving_patch, bad("x + (edited_codes - codes) @ decoder", "edited_codes @ decoder")), "drops the residual"
    assert fails(tests_mod.test_residual_preserving_patch, bad("x + (edited_codes - codes) @ decoder", "x + edited_codes @ decoder")), "adds the whole edited code"


def test_topk_sae_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "TopKSAE", old, new)  # noqa: E731
    assert fails(tests_mod.test_topk_sae, bad("pre.topk(self.k, dim=-1)", "pre.topk(self.k + 1, dim=-1)")), "keeps k + 1 features"
    assert fails(tests_mod.test_topk_sae, bad("t.relu((x - self.b_dec) @ self.W_enc + self.b_enc)", "(x - self.b_dec) @ self.W_enc + self.b_enc")), "no ReLU"
    assert fails(tests_mod.test_topk_sae, bad("z @ self.W_dec + self.b_dec", "z @ self.W_dec")), "decoder bias missing"


def test_sae_metrics_wrong_variants_fail(sol, tests_mod):
    bad = lambda name, old, new: variant(sol, name, old, new)  # noqa: E731
    assert fails(tests_mod.test_sae_metrics, sol.reconstruction_mse, bad("explained_variance", "(x - x.mean(0))", "x"), sol.active_features), "variance about zero"
    assert fails(tests_mod.test_sae_metrics, sol.reconstruction_mse, bad("explained_variance", "1 - ", ""), sol.active_features), "forgot 1 - "
    assert fails(tests_mod.test_sae_metrics, bad("reconstruction_mse", ".mean()", ".sum()"), sol.explained_variance, sol.active_features), "sum, not mean"
    assert fails(tests_mod.test_sae_metrics, sol.reconstruction_mse, sol.explained_variance, bad("active_features", ".any(0).sum()", ".sum()")), "counts firings, not features"


def test_top_patches_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "top_patches", old, new)  # noqa: E731
    assert fails(tests_mod.test_top_patches, bad("return idx, where[idx]", "return where[idx], idx")), "image and position swapped"
    assert fails(tests_mod.test_top_patches, bad("best.topk(min(n, len(best)))", "(-best).topk(min(n, len(best)))")), "weakest, not strongest"
    assert fails(tests_mod.test_top_patches, bad("z[..., feature].max(1)", "z[..., feature].min(1)")), "weakest position of each image"
    assert fails(tests_mod.test_top_patches, bad("min(n, len(best))", "n")), "crashes when n exceeds the number of images"


def test_steer_feature_hook_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "steer_feature_hook", old, new)  # noqa: E731
    assert fails(tests_mod.test_steer_feature_hook, bad("(value - z[..., features])", "value")), "adds the value without taking the old code away"
    assert fails(tests_mod.test_steer_feature_hook, bad("new = x + delta.to(x.dtype)", "new = (sae.decode(z) + delta).to(x.dtype)")), "replaces x with the reconstruction (loses the error)"
    assert fails(tests_mod.test_steer_feature_hook, bad("delta = delta * positions.to(delta.device)[None, :, None]", "pass")), "ignores positions"
    assert fails(tests_mod.test_steer_feature_hook, bad("if step not in steps:", "if False:")), "ignores steps"


def test_reconstruct_hook_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "reconstruct_hook", old, new)  # noqa: E731
    assert fails(tests_mod.test_reconstruct_hook, bad("new = sae.decode(sae.encode(x.float())).to(x.dtype)", "new = x")), "does nothing"
    assert fails(tests_mod.test_reconstruct_hook, bad("new = sae.decode(sae.encode(x.float())).to(x.dtype)", "new = (x + sae.decode(sae.encode(x.float()))).to(x.dtype)")), "adds"


def test_zero_shot_probs_wrong_variants_fail(sol, tests_mod):
    bad = lambda name, old, new: variant(sol, name, old, new)  # noqa: E731
    assert fails(tests_mod.test_zero_shot_probs, bad("zero_shot_probs", ".softmax(-1)", ".softmax(0)"), sol.expected_value), "softmax over the pictures"
    assert fails(tests_mod.test_zero_shot_probs, bad("zero_shot_probs", "temperature * ", ""), sol.expected_value), "ignores temperature"
    assert fails(tests_mod.test_zero_shot_probs, sol.zero_shot_probs, bad("expected_value", "probs @ values", "(probs * values).max(-1).values")), "max, not mean"


def test_feature_attribute_correlation_wrong_variants_fail(sol, tests_mod):
    bad = lambda old, new: variant(sol, "feature_attribute_correlation", old, new)  # noqa: E731
    assert fails(tests_mod.test_feature_attribute_correlation, bad("numerator / denominator.clamp_min(1e-12)", "numerator")), "covariance, not correlation"
    assert fails(tests_mod.test_feature_attribute_correlation, bad("t.where(denominator > 1e-12, numerator / denominator.clamp_min(1e-12), t.zeros_like(numerator))", "numerator / denominator")), "nan for a dead feature"
