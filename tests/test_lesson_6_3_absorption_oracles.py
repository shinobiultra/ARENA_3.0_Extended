"""6.3's exercise tests must pass the solutions and fail a deliberately wrong variant of each method."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter6_sparse_feature_methods" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter6_sparse_feature_methods.exercises.part3_sae_pathologies_dashboards.tests")
solutions = importlib.import_module(
    "chapter6_sparse_feature_methods.exercises.part3_sae_pathologies_dashboards.solutions"
)


# Part 1


def _encode_without_relu(x, encoder, bias):
    return x @ encoder + bias


def _precision_recall_swapped(activations, concept, threshold=0.0):
    precision, recall = solutions.precision_recall(activations, concept, threshold)
    return recall, precision


def _precision_recall_threshold_inclusive(activations, concept, threshold=0.0):
    active = np.asarray(activations) >= threshold
    positive = np.asarray(concept, dtype=bool)
    tp = np.count_nonzero(active & positive)
    return (float(tp / active.sum()) if active.any() else 0.0, float(tp / positive.sum()) if positive.any() else 0.0)


def _candidates_ignore_alternatives(concept, primary, alternatives, threshold=0.0):
    return np.asarray(concept, dtype=bool) & (primary <= threshold)


def _ablate_from_reconstruction(x, codes, decoder, indices):
    keep = [i for i in range(codes.shape[1]) if i not in list(indices)]
    return codes[:, keep] @ decoder[keep]


# Part 2


def _probe_bias_in_standardized_units(acts, labels, steps=500, lr=1e-2, weight_decay=1e-4):
    w, b = _fit_standardized(acts, labels, steps, lr, weight_decay)
    return w / acts.float().std(), b


def _fit_standardized(acts, labels, steps, lr, weight_decay):
    acts = acts.float()
    x = (acts - acts.mean(0)) / acts.std()
    w = t.zeros(acts.shape[1], requires_grad=True)
    b = t.zeros((), requires_grad=True)
    optimizer = t.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = t.nn.functional.binary_cross_entropy_with_logits(x @ w + b, labels.float())
        (loss + weight_decay * w.pow(2).sum()).backward()
        optimizer.step()
    return w.detach(), b.detach()


def _probe_without_standardizing_back(acts, labels, steps=500, lr=1e-2, weight_decay=1e-4):
    return _fit_standardized(acts, labels, steps, lr, weight_decay)


def _match_by_dot_product(W_dec, direction):
    return int((W_dec @ direction).argmax())


def _match_by_absolute_cosine(W_dec, direction):
    cosines = (W_dec / W_dec.norm(dim=1, keepdim=True)) @ (direction / direction.norm())
    return int(cosines.abs().argmax())


def _report_without_share_rule(codes, W_dec, probe_w, probe_b, acts, is_letter, main, min_share=0.4):
    return solutions.absorption_report(codes, W_dec, probe_w, probe_b, acts, is_letter, main, min_share=0.0)


def _report_rate_over_all_letter_words(codes, W_dec, probe_w, probe_b, acts, is_letter, main, min_share=0.4):
    report = solutions.absorption_report(codes, W_dec, probe_w, probe_b, acts, is_letter, main, min_share)
    report["absorption_rate"] = report["absorbed"].sum().item() / is_letter.sum().item()
    return report


def _report_ignoring_probe(codes, W_dec, probe_w, probe_b, acts, is_letter, main, min_share=0.4):
    always = t.full_like(probe_b, 1e9)
    return solutions.absorption_report(codes, W_dec, probe_w, always, acts, is_letter, main, min_share)


# Part 3


def _children_by_dot_product(parent_dir, wider_W_dec, k=3):
    values, indices = (wider_W_dec @ parent_dir).topk(k)
    return indices, values


def _split_tree_from_parent_only(parent_dir, decoders, k=2, children=solutions.children):
    return [(W.shape[0], children(parent_dir, W, k)[0].tolist()) for W in decoders]


# Part 4


def _contributions_summed_over_heads(z, W_enc):
    total = z.flatten(1) @ W_enc
    return total[:, None, :].expand(-1, z.shape[1], -1) / z.shape[1]


def _contributions_wrong_reshape(z, W_enc):
    n_heads, d_head = z.shape[-2:]
    return t.einsum("nhd,dhf->nhf", z, W_enc.reshape(d_head, n_heads, -1))


def _logit_effects_wrong_reshape(W_dec, W_O, W_U):
    n_heads, d_head, _ = W_O.shape
    return t.einsum("fdh,hdr,rv->fhv", W_dec.reshape(len(W_dec), d_head, n_heads), W_O, W_U)


# Part 5


def _record_with_unstable_sort(feature, label, words, activations, concept, logit_effects, vocab, k=10):
    record = solutions.dashboard_record(feature, label, words, activations, concept, logit_effects, vocab, k)
    record["top_examples"] = record["top_examples"][::-1]
    return record


def _record_precision_over_concept(feature, label, words, activations, concept, logit_effects, vocab, k=10):
    record = solutions.dashboard_record(feature, label, words, activations, concept, logit_effects, vocab, k)
    record["precision"], record["recall"] = 1.0, record["precision"]
    return record


def _validate_without_coverage(record, ablation_effect, control_effect, min_precision=0.6, min_recall=0.5):
    checks = {"precise": record["precision"] >= min_precision, "covers": True, "causal": ablation_effect > control_effect}
    checks["label_survives"] = all(checks.values())
    return checks


def _validate_strict_thresholds(record, ablation_effect, control_effect, min_precision=0.6, min_recall=0.5):
    checks = {
        "precise": record["precision"] > min_precision,
        "covers": record["recall"] > min_recall,
        "causal": ablation_effect > control_effect,
    }
    checks["label_survives"] = all(checks.values())
    return checks


def _url_without_www(model_id, sae_id, feature):
    return f"https://neuronpedia.org/{model_id}/{sae_id}/{feature}"


CASES = [
    ("test_encode_relu", "encode_relu", _encode_without_relu),
    ("test_precision_recall", "precision_recall", _precision_recall_swapped),
    ("test_precision_recall", "precision_recall", _precision_recall_threshold_inclusive),
    ("test_absorption_candidates", "absorption_candidates", _candidates_ignore_alternatives),
    ("test_ablate_features", "ablate_features", _ablate_from_reconstruction),
    ("test_first_letter_probe", "first_letter_probe", _probe_without_standardizing_back),
    ("test_first_letter_probe", "first_letter_probe", _probe_bias_in_standardized_units),
    ("test_match_feature_to_probe", "match_feature_to_probe", _match_by_dot_product),
    ("test_match_feature_to_probe", "match_feature_to_probe", _match_by_absolute_cosine),
    ("test_absorption_report", "absorption_report", _report_without_share_rule),
    ("test_absorption_report", "absorption_report", _report_rate_over_all_letter_words),
    ("test_absorption_report", "absorption_report", _report_ignoring_probe),
    ("test_children", "children", _children_by_dot_product),
    ("test_head_preactivation_contributions", "head_preactivation_contributions", _contributions_summed_over_heads),
    ("test_head_preactivation_contributions", "head_preactivation_contributions", _contributions_wrong_reshape),
    ("test_head_decoder_logit_effects", "head_decoder_logit_effects", _logit_effects_wrong_reshape),
    ("test_dashboard_record", "dashboard_record", _record_with_unstable_sort),
    ("test_dashboard_record", "dashboard_record", _record_precision_over_concept),
    ("test_validate_dashboard", "validate_dashboard", _validate_without_coverage),
    ("test_validate_dashboard", "validate_dashboard", _validate_strict_thresholds),
    ("test_neuronpedia_url", "neuronpedia_url", _url_without_www),
]


@pytest.mark.parametrize("test_name,solution_name", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, solution_name):
    getattr(tests, test_name)(getattr(solutions, solution_name))


@pytest.mark.parametrize("test_name,solution_name,wrong", CASES, ids=[c[2].__name__ for c in CASES])
def test_wrong_variant_fails(test_name, solution_name, wrong):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(wrong)


def test_split_tree_solution_passes():
    tests.test_split_tree(solutions.split_tree, solutions.children)


def test_split_tree_wrong_variant_fails():
    with pytest.raises(AssertionError):
        tests.test_split_tree(_split_tree_from_parent_only, solutions.children)
