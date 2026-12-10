"""6.1 SAE Variants: the section's own tests against the solutions, and deliberately wrong variants that must fail.

No model is downloaded: the loss-recovered splice is checked on a tiny random TransformerLens model, and everything else
on hand-worked numbers. The planted-toy pipeline gets a small end-to-end check that the five variants train.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter6_sparse_feature_methods.exercises.part1_sae_variants"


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
    tests_mod.test_planted_batch(sol.make_planted_dictionary, sol.sample_planted_batch)
    tests_mod.test_relu_and_topk_encoders(sol.relu_l1_encode, sol.topk_encode)
    tests_mod.test_batchtopk_encode(sol.batchtopk_encode)
    tests_mod.test_decode_and_loss(sol.decode_features, sol.sparse_autoencoder_loss)
    tests_mod.test_train_mean_mse(sol.train_mean_mse)
    tests_mod.test_dictionary_recovery(sol.dictionary_recovery)
    tests_mod.test_feature_selection(sol.select_feature_on_train, sol.heldout_auc)
    tests_mod.test_cross_seed_consistency(sol.cross_seed_consistency)
    tests_mod.test_causal_intervention(sol.causal_intervention)
    tests_mod.test_collect_activations(sol.collect_activations)
    tests_mod.test_ce_loss_recovered(sol.ce_loss_recovered)
    tests_mod.test_excess_kurtosis(sol.excess_kurtosis)


# --- Wrong variants: each must fail the test of the function it breaks --------------------------------------------


def test_planted_batch_wrong_variants_fail(sol, tests_mod):
    good_dictionary = sol.make_planted_dictionary
    good_sample = sol.sample_planted_batch
    unnormalised = variant(sol, "make_planted_dictionary", "F.normalize(t.randn(n_features, d_model, generator=generator), dim=-1)", "t.randn(n_features, d_model, generator=generator)")
    assert fails(tests_mod.test_planted_batch, unnormalised, good_sample), "dictionary rows must have unit norm"
    fresh = variant(sol, "sample_planted_batch", "activations = feature_acts @ dictionary", "dictionary = F.normalize(t.randn(dictionary.shape, generator=generator), dim=-1)\n    activations = feature_acts @ dictionary")
    assert fails(tests_mod.test_planted_batch, good_dictionary, fresh), "a fresh dictionary for every batch"
    weak = variant(sol, "sample_planted_batch", "0.5 + t.rand", "t.rand")
    assert fails(tests_mod.test_planted_batch, good_dictionary, weak), "strengths in [0, 1) instead of [0.5, 1.5)"
    unlabelled = variant(sol, "sample_planted_batch", "is_on[:, target_feature]", "is_on[:, 1]")
    assert fails(tests_mod.test_planted_batch, good_dictionary, unlabelled), "labels of the wrong feature"


def test_encoder_wrong_variants_fail(sol, tests_mod):
    before_relu = variant(sol, "topk_encode", "positive = F.relu(pre_acts)\n    values, indices = positive.topk(k, dim=-1)", "positive = F.relu(pre_acts)\n    values, indices = pre_acts.topk(k, dim=-1)")
    assert fails(tests_mod.test_relu_and_topk_encoders, sol.relu_l1_encode, before_relu), "selecting before the ReLU lets negatives use the budget"
    per_example = variant(sol, "batchtopk_encode", "values, indices = flat.topk(k * pre_acts.shape[0])", "values, indices = flat.topk(k)")
    assert fails(tests_mod.test_batchtopk_encode, per_example), "a budget of k in total instead of k per example"
    inclusive = variant(sol, "batchtopk_encode", "positive * (positive > threshold)", "positive * (positive >= threshold)")
    assert fails(tests_mod.test_batchtopk_encode, inclusive), "an activation at the threshold must stay off"
    ignores_threshold = variant(sol, "batchtopk_encode", "    if threshold is not None:\n        return positive * (positive > threshold)\n", "")
    assert fails(tests_mod.test_batchtopk_encode, ignores_threshold), "ignoring the inference threshold"


def test_loss_wrong_variants_fail(sol, tests_mod):
    mean_l1 = variant(sol, "sparse_autoencoder_loss", "acts.abs().sum(-1).mean()", "acts.abs().mean()")
    assert fails(tests_mod.test_decode_and_loss, sol.decode_features, mean_l1), "L1 averaged over features instead of summed"
    summed_mse = variant(sol, "sparse_autoencoder_loss", "F.mse_loss(x_hat, x)", "F.mse_loss(x_hat, x, reduction='sum')")
    assert fails(tests_mod.test_decode_and_loss, sol.decode_features, summed_mse), "summed squared error"
    no_bias = variant(sol, "decode_features", "acts @ W_dec + b_dec", "acts @ W_dec")
    assert fails(tests_mod.test_decode_and_loss, no_bias, sol.sparse_autoencoder_loss), "forgetting the decoder bias"


def test_metric_wrong_variants_fail(sol, tests_mod):
    held_out_mean = variant(sol, "train_mean_mse", "train_x.mean(0)", "heldout_x.mean(0)")
    assert fails(tests_mod.test_train_mean_mse, held_out_mean), "the baseline must use the train mean"
    learned_side = variant(sol, "dictionary_recovery", "best_for_true = cosine.max(dim=0).values", "best_for_true = cosine.max(dim=1).values")
    assert fails(tests_mod.test_dictionary_recovery, learned_side), "counting learned rows, so duplicates hide a missing feature"
    unsigned = variant(sol, "dictionary_recovery", "cosine = F.normalize(decoder, dim=-1) @ F.normalize(dictionary, dim=-1).T  # (learned, true)", "cosine = (F.normalize(decoder, dim=-1) @ F.normalize(dictionary, dim=-1).T).abs()  # (learned, true)")
    assert fails(tests_mod.test_dictionary_recovery, unsigned), "a sign-flipped row is not the planted feature"
    unnormalised = variant(sol, "dictionary_recovery", "F.normalize(decoder, dim=-1) @", "decoder @")
    assert fails(tests_mod.test_dictionary_recovery, unnormalised), "dot products instead of cosines"


def test_selection_wrong_variants_fail(sol, tests_mod):
    no_polarity = variant(sol, "select_feature_on_train", "polarity = 1 if auc >= 0.5 else -1", "polarity = 1")
    assert fails(tests_mod.test_feature_selection, no_polarity, sol.heldout_auc), "ignoring polarity"
    no_flip = variant(sol, "heldout_auc", "return auc if polarity == 1 else 1 - auc", "return auc")
    assert fails(tests_mod.test_feature_selection, sol.select_feature_on_train, no_flip), "not applying the frozen polarity"

    def reselects(acts, labels, feature, polarity):  # chooses again on held-out data: the leak
        return sol.heldout_auc(acts, labels, *sol.select_feature_on_train(acts, labels))

    assert fails(tests_mod.test_feature_selection, sol.select_feature_on_train, reselects), "choosing the feature on held-out labels"


def test_consistency_wrong_variants_fail(sol, tests_mod):
    one_way = variant(sol, "cross_seed_consistency", "scores += [cosine.max(dim=1).values.mean(), cosine.max(dim=0).values.mean()]", "scores += [cosine.max(dim=1).values.mean()]")
    assert fails(tests_mod.test_cross_seed_consistency, one_way), "matching in one direction only"
    unnormalised = variant(sol, "cross_seed_consistency", "F.normalize(dictionaries[i], dim=-1) @", "dictionaries[i] @")
    assert fails(tests_mod.test_cross_seed_consistency, unnormalised), "dot products instead of cosines"


def test_intervention_wrong_variants_fail(sol, tests_mod):
    not_unit = variant(sol, "causal_intervention", "control = F.normalize(control - (control @ target) * target, dim=0)", "control = control - (control @ target) * target")
    assert fails(tests_mod.test_causal_intervention, not_unit), "a control that is not unit length"
    not_orthogonal = variant(sol, "causal_intervention", "control = F.normalize(control - (control @ target) * target, dim=0)", "control = F.normalize(control, dim=0)")
    assert fails(tests_mod.test_causal_intervention, not_orthogonal), "a control that is not orthogonal to the target"
    first_row = variant(sol, "causal_intervention", "feature = int((rows @ target).argmax())", "feature = 0")
    assert fails(tests_mod.test_causal_intervention, first_row), "assuming the matching row is row 0"
    wrong_coefficients = variant(sol, "causal_intervention", "coefficients = on_acts[:, feature]", "coefficients = on_acts.sum(-1)")
    assert fails(tests_mod.test_causal_intervention, wrong_coefficients), "ablating with the wrong coefficients"


def test_splice_wrong_variants_fail(sol, tests_mod):
    with_bos = variant(sol, "collect_activations", "acts = cache[hook_name][:, 1:]", "acts = cache[hook_name]")
    assert fails(tests_mod.test_collect_activations, with_bos), "keeping the first position"
    zeroes_bos = variant(sol, "ce_loss_recovered", "act[:, 1:] = 0.0", "act[:, :] = 0.0")
    assert fails(tests_mod.test_ce_loss_recovered, zeroes_bos), "zero-ablating position 0 too"
    no_unscale = variant(sol, "ce_loss_recovered", "sae(act[:, 1:] * scale).reconstruction / scale", "sae(act[:, 1:] * scale).reconstruction")
    assert fails(tests_mod.test_ce_loss_recovered, no_unscale), "forgetting to scale the reconstruction back"
    no_scale = variant(sol, "ce_loss_recovered", "sae(act[:, 1:] * scale).reconstruction / scale", "sae(act[:, 1:]).reconstruction / scale")
    assert fails(tests_mod.test_ce_loss_recovered, no_scale), "giving the SAE unscaled activations"
    wrong_ratio = variant(sol, "ce_loss_recovered", "(zero - spliced) / (zero - clean)", "(zero - spliced) / zero")
    assert fails(tests_mod.test_ce_loss_recovered, wrong_ratio), "normalising by the zero-ablation loss"
    inverted = variant(sol, "ce_loss_recovered", "(zero - spliced) / (zero - clean)", "(spliced - clean) / (zero - clean)")
    assert fails(tests_mod.test_ce_loss_recovered, inverted), "the fraction lost instead of recovered"
    replaces_everything = variant(sol, "ce_loss_recovered", "act[:, 1:] = sae(act[:, 1:] * scale).reconstruction / scale", "act[:, :] = sae(act * scale).reconstruction / scale")
    assert fails(tests_mod.test_ce_loss_recovered, replaces_everything), "splicing position 0 as well"


def test_kurtosis_wrong_variants_fail(sol, tests_mod):
    assert fails(tests_mod.test_excess_kurtosis, variant(sol, "excess_kurtosis", "- 3", "")), "not subtracting 3"
    assert fails(tests_mod.test_excess_kurtosis, variant(sol, "excess_kurtosis", "centered.pow(2).mean(0).pow(2)", "centered.pow(2).mean(0)")), "dividing by the variance, not its square"


# --- The five variants train, and BatchTopK's inference threshold works ------------------------------------------------


def test_the_five_variants_train_on_the_planted_data(sol):
    utils = sol.utils
    dictionary = sol.make_planted_dictionary(n_features=8, d_model=6, seed=1)
    train = sol.sample_planted_batch(dictionary, n_examples=2048, seed=2)
    baseline = sol.train_mean_mse(train.activations, train.activations)
    for name in utils.VARIANTS:
        sae = sol.train_toy_sae(name, train, steps=150)
        with t.no_grad():
            out = sae(train.activations)
        error = float(((out.reconstruction - train.activations) ** 2).mean())
        assert error < 0.5 * baseline, f"{name} should reconstruct far better than the train mean ({error:.4f} against {baseline:.4f})"
        assert (out.acts >= 0).all()


def test_batchtopk_threshold_is_tracked_while_training(sol):
    utils = sol.utils
    dictionary = sol.make_planted_dictionary(n_features=8, d_model=6, seed=1)
    train = sol.sample_planted_batch(dictionary, n_examples=2048, seed=2)
    sae = sol.train_toy_sae("batchtopk", train, steps=150)
    assert sae.batch_threshold > 0, "training must record the smallest kept activation"
    with t.no_grad():
        one_by_one = t.cat([sae(train.activations[i : i + 1]).acts for i in range(50)])
        together = sae(train.activations[:50]).acts
    t.testing.assert_close(one_by_one, together, msg="at inference, an example's code must not depend on its batch-mates")
