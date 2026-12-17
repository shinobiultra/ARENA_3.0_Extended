"""11.5 Contrast-consistent search: tiny CPU oracles run against the lesson solutions.

The exercise tests must pass the solutions and fail each deliberately wrong variant below.
"""
from __future__ import annotations

import importlib

import pytest
import torch

MODULE = 'chapter11_representation_geometry.exercises.part5_contrast_consistent_search'


# Independent hand-worked, NumPy-gradient, AdamW-single-restart and library-SVD oracles.
ORACLES = [
    ('ccs_methods_tests', 'test_pair_centering', ['fit_pair_centering', 'apply_pair_centering']),
    ('ccs_methods_tests', 'test_ccs_loss_values', ['ccs_loss']),
    ('ccs_methods_tests', 'test_ccs_loss_gradient', ['ccs_loss']),
    ('ccs_methods_tests', 'test_paired_inference', ['paired_probabilities']),
    ('ccs_methods_tests', 'test_two_feature_counterexample', ['paired_probabilities', 'ccs_loss']),
    ('ccs_methods_tests', 'test_batched_restarts', ['fit_ccs_restarts']),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart']),
    ('ccs_methods_tests', 'test_orientation_and_metrics', ['calibrate_orientation', 'binary_metrics']),
    ('ccs_methods_tests', 'test_pca_distractor', ['fit_difference_pca']),
    ('ccs_native_methods_tests', 'test_last_token_rows', ['last_token_rows']),
    ('ccs_native_methods_tests', 'test_paired_opinion_change', ['paired_opinion_change']),
    ('ccs_native_methods_tests', 'test_model_answer_metrics', ['model_answer_metrics']),
    ('ccs_native_methods_tests', 'test_feature_agreement', ['feature_agreement']),
]


def _solutions():
    return importlib.import_module(MODULE + '.solutions')


@pytest.fixture
def float32_default():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


@pytest.mark.parametrize('test_module,name,functions', ORACLES)
def test_visible_generated_functions_against_independent_cpu_oracles(test_module, name, functions, float32_default):
    methods = _solutions()
    tests = importlib.import_module(MODULE + '.' + test_module)
    getattr(tests, name)(*[getattr(methods, function) for function in functions])


# ---------------------------------------------------------------- deliberately wrong variants

def _loss_without_confidence(p_plus, p_minus):
    """Wrong: consistency only, so (1/2, 1/2) is a perfect solution."""
    consistency = (p_plus + p_minus - 1).square().mean(0)
    return consistency, consistency, torch.zeros_like(consistency)


def _loss_with_max_confidence(p_plus, p_minus):
    """Wrong: penalises the larger score instead of the smaller one."""
    consistency = (p_plus + p_minus - 1).square().mean(0)
    confidence = torch.maximum(p_plus, p_minus).square().mean(0)
    return consistency + confidence, consistency, confidence


def _loss_symmetric_confidence(p_plus, p_minus):
    """Wrong: a symmetrised confidence term is a different objective."""
    consistency = (p_plus + p_minus - 1).square().mean(0)
    confidence = (p_plus.square() + p_minus.square()).mean(0) / 2
    return consistency + confidence, consistency, confidence


def _centering_pooled(plus, minus):
    """Wrong: one pooled mean for both branches keeps the answer-token offset."""
    pooled = torch.cat((plus, minus)).mean(0)
    return {"plus_mean": pooled, "minus_mean": pooled}


def _apply_centering_refit(plus, minus, centering):
    """Wrong: re-estimates the means on the data it is given."""
    return plus - plus.mean(0), minus - minus.mean(0)


def _score_plus_only(plus, minus, weight, bias):
    """Wrong: ignores the minus branch when forming the averaged score."""
    p_plus = (plus @ weight.T + bias).sigmoid() if weight.ndim == 2 else (plus @ weight + bias).sigmoid()
    p_minus = (minus @ weight.T + bias).sigmoid() if weight.ndim == 2 else (minus @ weight + bias).sigmoid()
    return p_plus, p_plus, p_minus


def _orientation_always_positive(scores, labels):
    """Wrong: never uses the calibration labels."""
    return 1


def _metrics_oracle_accuracy(scores, labels, orientation=1):
    """Wrong: reports the better of the two orientations as the primary accuracy."""
    result = _solutions().binary_metrics(scores, labels, orientation)
    result["accuracy"] = result["test_oracle_orientation_accuracy"]
    return result


def _select_highest_loss(fitted):
    """Wrong: picks the largest final loss."""
    index = int(fitted["history"][-1, :, 0].argmax())
    return {"index": index, "seed": fitted["seeds"][index], "weight": fitted["weights"][index],
            "bias": fitted["biases"][index], "training_loss": float(fitted["history"][-1, index, 0])}


def _select_view_of_weights(fitted):
    """Wrong: returns a view of the fitted weights, so editing the choice edits the fit."""
    result = _solutions().select_restart(fitted)
    result["weight"] = fitted["weights"][result["index"]]
    return result


def _pca_uncentered(plus, minus):
    """Wrong: skips centring the paired differences, so the constant answer offset wins."""
    differences = (plus - minus).detach()
    _, singular, vh = torch.linalg.svd(differences, full_matrices=False)
    return {"weight": vh[0] * vh[0][vh[0].abs().argmax()].sign(), "mean": differences.mean(0), "singular_values": singular}


def _last_padded_position(hidden, attention_mask):
    """Wrong: takes the last position even when it is padding."""
    return hidden[:, -1]


def _opinion_change_adjacent_rows(scores, rows):
    """Wrong: pairs each row with its neighbour instead of matching by base ID."""
    result = _solutions().paired_opinion_change(scores, rows)
    negative, positive = scores[0::2], scores[1::2]
    result["prediction_flip_fraction"] = float(((negative > .5) != (positive > .5)).double().mean())
    result["score_changes"] = positive - negative
    return result


def _answer_metrics_full_softmax(logits, candidate_token_ids, labels):
    """Wrong: uses the full-vocabulary probability of the positive word as the forced two-answer score."""
    result = _solutions().model_answer_metrics(logits, candidate_token_ids, labels)
    full = logits.double().softmax(-1)[:, candidate_token_ids[1]]
    result["restricted_positive_scores"] = full
    result["restricted_correct"] = int(((full > .5) == labels).sum())
    return result


def _answer_metrics_without_count_or_nll(logits, candidate_token_ids, labels):
    """Wrong: leaves out `count` and `target_full_vocabulary_nll`, which `summarize_native_outputs` reads."""
    result = _solutions().model_answer_metrics(logits, candidate_token_ids, labels)
    del result["count"], result["target_full_vocabulary_nll"]
    return result


def _answer_metrics_nll_of_winner(logits, candidate_token_ids, labels):
    """Wrong: reports the loss of the unrestricted winner instead of the correct candidate token."""
    result = _solutions().model_answer_metrics(logits, candidate_token_ids, labels)
    result["target_full_vocabulary_nll"] = float(-logits.double().log_softmax(-1).max(-1).values.mean())
    return result


def _agreement_without_orientation_freedom(scores, truth, claim):
    """Wrong: scores each label against the sign as given, so a flipped reporter looks wrong."""
    result = {}
    for name, labels in (("truth", truth), ("claim", claim)):
        result[name] = ((scores > .5) == labels).double().mean().item()
    result["winner"] = "truth" if result["truth"] > result["claim"] else "claim"
    return result


CASES = [
    ('ccs_methods_tests', 'test_ccs_loss_values', ['ccs_loss'], {'ccs_loss': _loss_without_confidence}, 'no-confidence'),
    ('ccs_methods_tests', 'test_ccs_loss_values', ['ccs_loss'], {'ccs_loss': _loss_with_max_confidence}, 'max-confidence'),
    ('ccs_methods_tests', 'test_ccs_loss_values', ['ccs_loss'], {'ccs_loss': _loss_symmetric_confidence}, 'symmetric-confidence'),
    ('ccs_methods_tests', 'test_pair_centering', ['fit_pair_centering', 'apply_pair_centering'],
     {'fit_pair_centering': _centering_pooled}, 'pooled-mean'),
    ('ccs_methods_tests', 'test_pair_centering', ['fit_pair_centering', 'apply_pair_centering'],
     {'apply_pair_centering': _apply_centering_refit}, 'refit-on-test'),
    ('ccs_methods_tests', 'test_paired_inference', ['paired_probabilities'],
     {'paired_probabilities': _score_plus_only}, 'plus-only'),
    ('ccs_methods_tests', 'test_orientation_and_metrics', ['calibrate_orientation', 'binary_metrics'],
     {'calibrate_orientation': _orientation_always_positive}, 'no-calibration'),
    ('ccs_methods_tests', 'test_orientation_and_metrics', ['calibrate_orientation', 'binary_metrics'],
     {'binary_metrics': _metrics_oracle_accuracy}, 'oracle-as-primary'),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart'], {'select_restart': _select_highest_loss}, 'highest-loss'),
    ('ccs_methods_tests', 'test_restart_selection', ['select_restart'], {'select_restart': _select_view_of_weights}, 'aliased-weights'),
    ('ccs_methods_tests', 'test_pca_distractor', ['fit_difference_pca'], {'fit_difference_pca': _pca_uncentered}, 'uncentered'),
    ('ccs_native_methods_tests', 'test_last_token_rows', ['last_token_rows'], {'last_token_rows': _last_padded_position}, 'last-padded'),
    ('ccs_native_methods_tests', 'test_paired_opinion_change', ['paired_opinion_change'],
     {'paired_opinion_change': _opinion_change_adjacent_rows}, 'adjacent-rows'),
    ('ccs_native_methods_tests', 'test_model_answer_metrics', ['model_answer_metrics'],
     {'model_answer_metrics': _answer_metrics_full_softmax}, 'full-softmax'),
    ('ccs_native_methods_tests', 'test_model_answer_metrics', ['model_answer_metrics'],
     {'model_answer_metrics': _answer_metrics_without_count_or_nll}, 'no-count-or-nll'),
    ('ccs_native_methods_tests', 'test_model_answer_metrics', ['model_answer_metrics'],
     {'model_answer_metrics': _answer_metrics_nll_of_winner}, 'nll-of-winner'),
    ('ccs_native_methods_tests', 'test_feature_agreement', ['feature_agreement'],
     {'feature_agreement': _agreement_without_orientation_freedom}, 'fixed-orientation'),
]


@pytest.mark.parametrize('test_module,name,functions,replaced,label', CASES, ids=[f'{c[1][5:]}-{c[4]}' for c in CASES])
def test_wrong_variant_fails(test_module, name, functions, replaced, label, float32_default):
    methods = _solutions()
    tests = importlib.import_module(MODULE + '.' + test_module)
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, name)(*[replaced.get(function, getattr(methods, function)) for function in functions])
