"""8.6's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter8_automated_circuits" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

PACKAGE = "chapter8_automated_circuits.exercises.part6_sparse_feature_circuits"
tests = importlib.import_module(f"{PACKAGE}.tests")
solutions = importlib.import_module(f"{PACKAGE}.solutions")

# Part 1


def _patch_whole_source(clean_src, corrupt_src, edges, metric):
    receivers = clean_src @ edges
    base = metric(receivers)
    scores = t.zeros_like(edges)
    for i in range(edges.shape[0]):
        for j in range(edges.shape[1]):
            patched = receivers - (clean_src[i] - corrupt_src[i]) * edges[i]
            scores[i, j] = base - metric(patched)
    return scores


def _patch_forgets_weight(clean_src, corrupt_src, edges, metric):
    receivers = clean_src @ edges
    base = metric(receivers)
    scores = t.zeros_like(edges)
    for i in range(edges.shape[0]):
        for j in range(edges.shape[1]):
            patched = receivers.clone()
            patched[j] -= clean_src[i] - corrupt_src[i]
            scores[i, j] = base - metric(patched)
    return scores


def _patch_sign_flipped(clean_src, corrupt_src, edges, metric):
    return -solutions.exact_edge_patch_scores(clean_src, corrupt_src, edges, metric)


def _ig_gradient_at_corrupt(clean_src, corrupt_src, edges, metric, steps=1):
    r_clean, r_corrupt = clean_src @ edges, corrupt_src @ edges
    grad_sum = t.zeros_like(r_clean)
    for k in range(steps):
        point = (r_corrupt + k / steps * (r_clean - r_corrupt)).requires_grad_(True)
        metric(point).backward()
        grad_sum += point.grad
    return (clean_src - corrupt_src)[:, None] * edges * (grad_sum / steps)[None, :]


def _ig_forgets_edge_weight(clean_src, corrupt_src, edges, metric, steps=1):
    scores = solutions.edge_scores_ig(clean_src, corrupt_src, edges, metric, steps)
    return scores / t.where(edges == 0, t.ones_like(edges), edges)


def _ig_no_average(clean_src, corrupt_src, edges, metric, steps=1):
    return solutions.edge_scores_ig(clean_src, corrupt_src, edges, metric, 1)


# Part 2


def _nodes_without_error(sae, resid):
    features = sae.encode(resid)
    return features, t.zeros_like(resid)


def _nodes_error_of_half_reconstruction(sae, resid):
    features = sae.encode(resid)
    return features, resid - 0.5 * sae.decode(features)


def _layer_scores_skip_error(sae, clean_resid, corrupt_resid, grad):
    feature_scores, error_scores = solutions.layer_node_scores(sae, clean_resid, corrupt_resid, grad)
    return feature_scores, t.zeros_like(error_scores)


def _layer_scores_wrong_direction(sae, clean_resid, corrupt_resid, grad):
    return solutions.layer_node_scores(sae, corrupt_resid, clean_resid, grad)


def _layer_scores_grad_not_projected(sae, clean_resid, corrupt_resid, grad):
    feature_scores, error_scores = solutions.layer_node_scores(sae, clean_resid, corrupt_resid, grad)
    f_c, f_k = sae.encode(clean_resid), sae.encode(corrupt_resid)
    return ((f_c - f_k) * grad.sum(-1, keepdim=True)).mean(0), error_scores


def _threshold_strict(feature_scores, error_scores, tau):
    return [s.abs() > tau for s in feature_scores], error_scores.abs() > tau


def _threshold_positive_only(feature_scores, error_scores, tau):
    return [s >= tau for s in feature_scores], error_scores >= tau


def _restrict_keeps_all_error(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error):
    features, error = solutions.sae_nodes_with_error(sae, resid)
    features = t.where(keep_features, features, corrupt_features)
    return sae.decode(features) + error


def _restrict_swapped(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error):
    features, error = solutions.sae_nodes_with_error(sae, resid)
    features = t.where(keep_features, corrupt_features, features)
    error = t.where(keep_error[..., None], corrupt_error, error)
    return sae.decode(features) + error


def _restrict_drops_error_everywhere(sae, resid, keep_features, keep_error, corrupt_features, corrupt_error):
    features, _ = solutions.sae_nodes_with_error(sae, resid)
    features = t.where(keep_features, features, corrupt_features)
    return sae.decode(features)


def _random_graph_too_big(masks, pool, generator):
    return solutions.random_graph_like([m | m for m in masks], [p.clone() for p in pool], generator)[:-1] + [masks[-1]]


def _random_graph_outside_pool(masks, pool, generator):
    everything = [t.ones_like(p) for p in pool]
    return solutions.random_graph_like(masks, everything, generator)


def _random_graph_copies_graph(masks, pool, generator):
    return [m.clone() for m in masks]


def _skip_ignores_gate(delta_up, W_dec_up, W_enc_down, gate, grad_down):
    return solutions.skip_edge_scores(delta_up, W_dec_up, W_enc_down, t.ones_like(gate), grad_down)


def _skip_sums_over_prompts(delta_up, W_dec_up, W_enc_down, gate, grad_down):
    return solutions.skip_edge_scores(delta_up, W_dec_up, W_enc_down, gate, grad_down) * delta_up.shape[0]


def _skip_ignores_downstream_gradient(delta_up, W_dec_up, W_enc_down, gate, grad_down):
    return solutions.skip_edge_scores(delta_up, W_dec_up, W_enc_down, gate, t.ones_like(grad_down))


# Part 3


def _probe_not_raw_units(x, y, steps=300):
    mean, std = x.mean(0), x.std(0) + 1e-6
    z = (x - mean) / std
    w = t.zeros(x.shape[1], requires_grad=True)
    b = t.zeros((), requires_grad=True)
    optimizer = t.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = t.nn.functional.binary_cross_entropy_with_logits(z @ w + b, y.float())
        loss.backward()
        optimizer.step()
    return (w / std).detach(), b.detach()


def _probe_without_training(x, y, steps=300):
    return t.zeros(x.shape[1]), t.zeros(())


def _attribution_without_contrast(w, W_dec, features, labels):
    return (W_dec @ w) * features.mean(0)


def _attribution_without_projection(w, W_dec, features, labels):
    return features[labels == 1].mean(0) - features[labels == 0].mean(0)


def _ablate_reports_mean_group(x_train, y_train, f_train, W_dec, ids, x_test, y_test, f_test, g_test):
    result = solutions.ablate_and_retrain(x_train, y_train, f_train, W_dec, ids, x_test, y_test, f_test, g_test)
    result["worst_group_accuracy"] = result["accuracy"]
    return result


def _ablate_does_nothing(x_train, y_train, f_train, W_dec, ids, x_test, y_test, f_test, g_test):
    return solutions.ablate_and_retrain(x_train, y_train, f_train, W_dec, [], x_test, y_test, f_test, g_test)


CASES = [
    (
        "test_exact_edge_patch_scores",
        "exact_edge_patch_scores",
        [_patch_whole_source, _patch_forgets_weight, _patch_sign_flipped],
    ),
    ("test_edge_scores_ig", "edge_scores_ig", [_ig_gradient_at_corrupt, _ig_forgets_edge_weight, _ig_no_average]),
    ("test_sae_nodes_with_error", "sae_nodes_with_error", [_nodes_without_error, _nodes_error_of_half_reconstruction]),
    (
        "test_layer_node_scores",
        "layer_node_scores",
        [_layer_scores_skip_error, _layer_scores_wrong_direction, _layer_scores_grad_not_projected],
    ),
    (
        "test_skip_edge_scores",
        "skip_edge_scores",
        [_skip_ignores_gate, _skip_sums_over_prompts, _skip_ignores_downstream_gradient],
    ),
    ("test_threshold_feature_graph", "threshold_feature_graph", [_threshold_strict, _threshold_positive_only]),
    (
        "test_restrict_to_graph",
        "restrict_to_graph",
        [_restrict_keeps_all_error, _restrict_swapped, _restrict_drops_error_everywhere],
    ),
    ("test_random_graph_like", "random_graph_like", [_random_graph_outside_pool, _random_graph_copies_graph]),
    ("test_train_probe", "train_probe", [_probe_not_raw_units, _probe_without_training]),
    (
        "test_probe_feature_attribution",
        "probe_feature_attribution",
        [_attribution_without_contrast, _attribution_without_projection],
    ),
    ("test_ablate_and_retrain", "ablate_and_retrain", [_ablate_reports_mean_group, _ablate_does_nothing]),
]


@pytest.mark.parametrize("test_name, solution_name, _wrong", CASES)
def test_solution_passes(test_name, solution_name, _wrong):
    getattr(tests, test_name)(getattr(solutions, solution_name))


@pytest.mark.parametrize(
    "test_name, wrong",
    [(test_name, wrong) for test_name, _, variants in CASES for wrong in variants],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_wrong_variant_fails(test_name, wrong):
    with pytest.raises((AssertionError, RuntimeError, ValueError, TypeError)):
        getattr(tests, test_name)(wrong)
