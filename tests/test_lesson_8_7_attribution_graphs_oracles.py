"""8.7's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter8_automated_circuits" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter8_automated_circuits.exercises.part7_attribution_graphs.tests")
solutions = importlib.import_module("chapter8_automated_circuits.exercises.part7_attribution_graphs.solutions")
S = solutions


# --- Part 1: the planted graph ---------------------------------------------------------------------------


def _effects_relative_to_corrupt(circuit):
    """Wrong: scores each edge by the metric *with* only that edge, instead of the drop from removing it."""
    out = t.zeros_like(circuit.weights)
    for s, d in S.edge_list(circuit):
        mask = t.zeros_like(circuit.weights)
        mask[s, d] = 1.0
        out[s, d] = float(S.planted_metric(circuit, edge_mask=mask))
    return out


def _ig_endpoint_gradient(circuit, ig_steps=16):
    """Wrong: the plain gradient at gates = 1 (no integration)."""
    active = (circuit.weights != 0).float()
    gates = active.clone().requires_grad_(True)
    (grad,) = t.autograd.grad(S.planted_metric(circuit, edge_mask=gates), gates)
    return grad * active


def _ig_left_riemann(circuit, ig_steps=16):
    """Wrong: left Riemann sum (alpha = k / n) instead of the midpoint rule."""
    active = (circuit.weights != 0).float()
    scores = t.zeros_like(circuit.weights)
    for k in range(ig_steps):
        gates = (active * k / ig_steps).requires_grad_(True)
        (grad,) = t.autograd.grad(S.planted_metric(circuit, edge_mask=gates), gates)
        scores += grad * active
    return scores / ig_steps


def _minimality_from_full_graph(circuit, edges):
    """Wrong (the old bug): each edge's drop is measured in the full graph, so it equals faithfulness for a path."""
    clean = float(S.planted_metric(circuit))
    drops = []
    for s, d in edges:
        mask = t.ones_like(circuit.weights)
        mask[s, d] = 0.0
        drops.append(clean - float(S.planted_metric(circuit, edge_mask=mask)))
    return min(drops) / clean


# --- Part 2: influence and pruning -----------------------------------------------------------------------


def _influence_direct_only(graph):
    A = graph.adjacency.abs()
    return (A / A.sum(1, keepdim=True).clamp_min(1e-12))[-1]


def _influence_unnormalised(graph):
    A = graph.adjacency.abs()
    n = graph.n_feat
    step = A[-1].clone()
    total = step.clone()
    for _ in range(graph.n_layers + 1):
        step = step[:n] @ A[:n]
        total += step
    return total


def _prune_inclusive(graph, node_frac=0.8):
    influence = S.node_influence(graph)[: graph.n_feat]
    order = influence.argsort(descending=True)
    cumulative = influence[order].cumsum(0) / influence.sum()
    return order[: int((cumulative <= node_frac).sum())].sort().values


def _error_share_without_embeddings(graph, keep):
    influence = S.node_influence(graph)
    n, n_err = graph.n_feat, graph.n_err
    error = influence[n : n + n_err].sum()
    return float(error / (error + influence[keep].sum()))


def _group_by_layer_only(graph, keep):
    groups = {}
    for i in keep.tolist():
        groups.setdefault((int(graph.feat_layer[i]), 0), []).append(i)
    return dict(sorted(groups.items()))


# --- Part 3: prediction ------------------------------------------------------------------------------------


def _predicted_without_dividing_by_activation(graph, keep, remove, propagate=True):
    n = graph.n_feat
    A = graph.adjacency
    removed = t.zeros(n, dtype=t.bool)
    removed[list(remove)] = True
    r = t.zeros(n)
    r[removed] = -1.0
    if propagate:
        in_graph = t.zeros(n, dtype=t.bool)
        in_graph[keep] = True
        for layer in range(graph.n_layers):
            idx = ((graph.feat_layer == layer) & in_graph & ~removed).nonzero().squeeze(-1)
            r[idx] = A[idx, :n] @ r
    return float(A[-1, :n] @ r)


def _predicted_ignoring_pruning(graph, keep, remove, propagate=True):
    return S.predicted_effect(graph, t.arange(graph.n_feat), remove, propagate)


def _predicted_direct_only(graph, keep, remove, propagate=True):
    return S.predicted_effect(graph, keep, remove, propagate=False)


# --- Part 3: the intervention, its control and the comparison -------------------------------------------------


def _effect_in_replacement_model(model, transcoders, graph, *args, **kwargs):
    """Wrong (the old bug): every MLP is a transcoder plus its clean error, so GPT-2's own MLPs never respond."""
    with model.hooks(fwd_hooks=S.replacement_hooks(model, transcoders, graph)):
        return S.real_effect(model, transcoders, graph, *args, **kwargs)


def _effect_ignores_freeze(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    return S.real_effect(model, transcoders, graph, sets, metric_fn, dose=dose)


def _effect_freezes_attention_only(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    return S.real_effect(model, transcoders, graph, sets, metric_fn, freeze=("hook_pattern",) if freeze else (), dose=dose)


def _effect_scaled_by_dose(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    """Wrong: removes everything and scales the answer, as if the model were linear."""
    return S.real_effect(model, transcoders, graph, sets, metric_fn, freeze=freeze) * t.as_tensor(dose)


def _effect_adds_the_write(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    return S.real_effect(model, transcoders, graph, sets, metric_fn, freeze=freeze, dose=(-t.as_tensor(dose)).tolist())


def _effect_every_position(model, transcoders, graph, sets, metric_fn, freeze=(), dose=1.0):
    """Wrong: subtracts the write at all positions."""
    doses = t.as_tensor(dose, dtype=t.float32).expand(len(sets))
    writes = t.zeros(graph.n_layers, len(sets), 1, model.cfg.d_model)
    for b, features in enumerate(sets):
        for i in features:
            layer = int(graph.feat_layer[i])
            writes[layer, b, 0] += doses[b] * graph.feat_act[i] * transcoders[layer].W_dec[graph.feat_id[i]]
    hooks = [(f"blocks.{layer}.hook_mlp_out", lambda act, hook: act - writes[hook.layer()]) for layer in range(graph.n_layers)]
    out = model.run_with_hooks(graph.tokens.expand(len(sets), -1), fwd_hooks=hooks)
    return metric_fn(out) - graph.metric_value


def _control_from_the_whole_layer(graph, groups):
    """Wrong: matches activation but lets the control sit at any position."""
    controls = {}
    for (layer, pos), features in groups.items():
        pool = [i for i in range(graph.n_feat) if int(graph.feat_layer[i]) == layer and i not in features]
        pool.sort(key=lambda j: min(abs(float(graph.feat_act[j] - graph.feat_act[i])) for i in features))
        controls[(layer, pos)] = pool[: len(features)] if len(pool) >= len(features) else None
    return controls


def _control_unmatched(graph, groups):
    """Wrong: right site and size, but the weakest features instead of the nearest in activation."""
    controls = {}
    for (layer, pos), features in groups.items():
        pool = [i for i in range(graph.n_feat)
                if (int(graph.feat_layer[i]), int(graph.feat_pos[i])) == (layer, pos) and i not in features]
        pool.sort(key=lambda j: float(graph.feat_act[j]))
        controls[(layer, pos)] = pool[: len(features)] if len(pool) >= len(features) else None
    return controls


def _control_with_repeats(graph, groups):
    """Wrong: the same candidate can stand in for two features."""
    controls = {}
    for (layer, pos), features in groups.items():
        pool = [i for i in range(graph.n_feat)
                if (int(graph.feat_layer[i]), int(graph.feat_pos[i])) == (layer, pos) and i not in features]
        nearest = [min(pool, key=lambda j: abs(float(graph.feat_act[j] - graph.feat_act[i]))) for i in features]
        controls[(layer, pos)] = nearest if len(pool) >= len(features) else None
    return controls


def _control_too_small(graph, groups):
    """Wrong: returns whatever the site has instead of None."""
    controls = S.matched_control(graph, groups)
    return {key: [] if control is None else control for key, control in controls.items()}


def _shift_unpaired(predicted, free, frozen, n_boot=4000, seed=0):
    """Wrong: a different resample for each correlation."""
    gen, n = t.Generator().manual_seed(seed), len(predicted)
    a, b = t.randint(n, (n_boot, n), generator=gen), t.randint(n, (n_boot, n), generator=gen)
    shift = S.pearson(predicted[a], frozen[a]) - S.pearson(predicted[b], free[b])
    lo, hi = t.quantile(shift, t.tensor([0.025, 0.975])).tolist()
    return float(S.pearson(predicted, free)), float(S.pearson(predicted, frozen)), (lo, hi)


def _shift_reversed(predicted, free, frozen, n_boot=4000, seed=0):
    r_free, r_frozen, (lo, hi) = S.agreement_shift(predicted, free, frozen, n_boot, seed)
    return r_free, r_frozen, (-hi, -lo)


CASES = [
    ("test_exact_edge_ablation_effects", ("exact_edge_ablation_effects", "make_planted_circuit"),
     {"exact_edge_ablation_effects": _effects_relative_to_corrupt}, "edge-alone"),
    ("test_integrated_edge_attribution_scores", ("integrated_edge_attribution_scores", "make_planted_circuit"),
     {"integrated_edge_attribution_scores": _ig_endpoint_gradient}, "endpoint-gradient"),
    ("test_integrated_edge_attribution_scores", ("integrated_edge_attribution_scores", "make_planted_circuit"),
     {"integrated_edge_attribution_scores": _ig_left_riemann}, "left-riemann"),
    ("test_minimality", ("minimality", "faithfulness", "make_planted_circuit"),
     {"minimality": _minimality_from_full_graph}, "full-graph-drops"),
    ("test_node_influence", ("node_influence", "Graph"), {"node_influence": _influence_direct_only}, "direct-only"),
    ("test_node_influence", ("node_influence", "Graph"), {"node_influence": _influence_unnormalised}, "unnormalised"),
    ("test_prune_graph", ("prune_graph", "Graph"), {"prune_graph": _prune_inclusive}, "inclusive-cutoff"),
    ("test_error_node_share", ("error_node_share", "Graph"),
     {"error_node_share": _error_share_without_embeddings}, "no-embeddings"),
    ("test_group_supernodes", ("group_supernodes", "Graph"), {"group_supernodes": _group_by_layer_only}, "layer-only"),
    ("test_predicted_effect", ("predicted_effect", "Graph"),
     {"predicted_effect": _predicted_without_dividing_by_activation}, "no-division"),
    ("test_predicted_effect", ("predicted_effect", "Graph"),
     {"predicted_effect": _predicted_ignoring_pruning}, "ignores-pruning"),
    ("test_predicted_effect", ("predicted_effect", "Graph"), {"predicted_effect": _predicted_direct_only}, "no-propagation"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_in_replacement_model}, "replacement-model"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_ignores_freeze}, "ignores-freeze"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_freezes_attention_only}, "freezes-attention-only"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_scaled_by_dose}, "scales-the-answer"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_adds_the_write}, "adds-the-write"),
    ("test_real_effect", ("real_effect", "Graph", "Transcoder"), {"real_effect": _effect_every_position}, "every-position"),
    ("test_matched_control", ("matched_control", "Graph"), {"matched_control": _control_from_the_whole_layer}, "whole-layer"),
    ("test_matched_control", ("matched_control", "Graph"), {"matched_control": _control_unmatched}, "weakest-features"),
    ("test_matched_control", ("matched_control", "Graph"), {"matched_control": _control_with_repeats}, "repeats"),
    ("test_matched_control", ("matched_control", "Graph"), {"matched_control": _control_too_small}, "smaller-set"),
    ("test_agreement_shift", ("agreement_shift",), {"agreement_shift": _shift_unpaired}, "unpaired"),
    ("test_agreement_shift", ("agreement_shift",), {"agreement_shift": _shift_reversed}, "reversed"),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(solutions, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(*_arguments(names, replaced))


def test_the_graph_is_exact_in_its_own_world():
    """With everything frozen and a tiny dose, predictions match the replacement model but not the model itself."""
    model, transcoders, graph, metric = tests.tiny_model_and_graph(S.Graph, S.Transcoder)
    model.tokenizer = SimpleNamespace(decode=lambda token: str(int(token)), padding_side="right")
    graph = S.build_replacement_graph(model, transcoders, graph.tokens, metric)
    everything = t.arange(graph.n_feat)
    groups = list(S.group_supernodes(graph, everything).values())
    predicted = t.tensor([S.predicted_effect(graph, everything, s) for s in groups])
    args = (model, transcoders, graph, groups, metric, ("hook_pattern", "hook_scale"), 0.002)
    in_model = S.real_effect(*args) / 0.002
    with model.hooks(fwd_hooks=S.replacement_hooks(model, transcoders, graph)):
        in_replacement = S.real_effect(*args) / 0.002
    t.testing.assert_close(in_replacement, predicted, atol=2e-2, rtol=2e-2)
    assert float((in_model - predicted).abs().max()) > 0.1
