"""8.7's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path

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
