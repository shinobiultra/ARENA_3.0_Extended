"""Tests for [8.7] Circuit Tracing with Attribution Graphs."""

from __future__ import annotations

from collections.abc import Callable

import torch as t


def toy_graph(Graph) -> object:
    """A hand-built graph: 2 layers, 2 positions, three features, the metric.

    Columns: features f0, f1 (layer 0, position 1) and f2 (layer 1, position 1); error nodes (layer, position) in
    row-major order; embeddings by position. Rows: f0, f1, f2, metric.
    """
    A = t.zeros(4, 3 + 4 + 2)
    A[0, 8] = 2.0  # embedding (position 1) -> f0
    A[1, 8], A[1, 4] = 0.5, 0.5  # embedding and error (0, 1) -> f1
    A[2, 0], A[2, 1], A[2, 6] = 1.0, -0.5, 0.5  # f0, f1 and error (1, 1) -> f2
    A[3, 0], A[3, 2], A[3, 6] = 0.5, 2.0, 0.25  # f0, f2 and error (1, 1) -> metric
    return Graph(
        tokens=t.zeros(1, 2, dtype=t.long),
        token_strs=["<bos>", "x"],
        feat_layer=t.tensor([0, 0, 1]),
        feat_pos=t.tensor([1, 1, 1]),
        feat_id=t.tensor([5, 7, 3]),
        feat_act=t.tensor([2.0, 1.0, 2.0]),
        adjacency=A,
        n_layers=2,
        n_pos=2,
        metric_value=1.0,
    )


def test_exact_edge_ablation_effects(exact_edge_ablation_effects: Callable, make_planted_circuit: Callable) -> None:
    circuit = make_planted_circuit()
    effects = exact_edge_ablation_effects(circuit)
    assert effects.shape == circuit.weights.shape, "Return one effect per (source, target) pair."
    expected = {(3, 6): 1.716, (2, 3): 1.716, (1, 2): 1.956, (0, 1): 1.9776, (2, 6): 0.24, (5, 6): 0.03735}
    for (s, d), value in expected.items():
        t.testing.assert_close(
            float(effects[s, d]), value, atol=1e-4, rtol=0,
            msg=f"Removing edge {s}->{d} alone should drop the metric by {value}: every path through it is lost.",
        )
    assert float(effects[circuit.weights == 0].abs().sum()) == 0, "Non-edges must score 0."
    print("All tests in `test_exact_edge_ablation_effects` passed!")


def test_integrated_edge_attribution_scores(integrated: Callable, make_planted_circuit: Callable) -> None:
    circuit = make_planted_circuit()
    scores = integrated(circuit, ig_steps=64)
    t.testing.assert_close(
        float(scores.sum()), 1.99335, atol=2e-3, rtol=0,
        msg="IG scores should sum to the clean metric (completeness): check the gates run from 0 to 1.",
    )
    t.testing.assert_close(
        float(scores[3, 6]), 1.716 / 4, atol=2e-3, rtol=0,
        msg="The planted path's last edge should get a quarter of the path's 1.716: IG shares a path among its edges.",
    )
    t.testing.assert_close(
        float(integrated(circuit, ig_steps=1)[3, 6]), 1.716 * 0.5**3, atol=1e-5, rtol=0,
        msg="With one step, evaluate the gradient once with every gate at 0.5 (the midpoint rule).",
    )
    assert float(scores[circuit.weights == 0].abs().sum()) == 0, "Non-edges must score 0."
    print("All tests in `test_integrated_edge_attribution_scores` passed!")


def test_minimality(minimality: Callable, faithfulness: Callable, make_planted_circuit: Callable) -> None:
    circuit = make_planted_circuit()
    path = [(0, 1), (1, 2), (2, 3), (3, 6)]
    t.testing.assert_close(
        minimality(circuit, path), 1.716 / 1.99335, atol=1e-4, rtol=0,
        msg="For a chain, removing any edge removes the whole path: minimality equals faithfulness.",
    )
    padded = [*path, (0, 4)]
    t.testing.assert_close(
        minimality(circuit, padded), 0.0, atol=1e-6, rtol=0,
        msg="A dead-end edge costs nothing to remove, so the padded circuit's minimality is 0.",
    )
    t.testing.assert_close(faithfulness(circuit, padded), faithfulness(circuit, path), atol=1e-6, rtol=0)
    with_shortcut = [*path, (2, 6)]
    t.testing.assert_close(
        minimality(circuit, with_shortcut), 0.24 / 1.99335, atol=1e-4, rtol=0,
        msg="Remove each edge from the *circuit* (not from the full graph): the weakest edge here is the shortcut.",
    )
    print("All tests in `test_minimality` passed!")


def test_node_influence(node_influence: Callable, Graph) -> None:
    graph = toy_graph(Graph)
    influence = node_influence(graph)
    assert influence.shape == (9,), "Return one influence per column: features, error nodes, embeddings."
    expected = t.tensor([6, 2, 8, 0, 1, 0, 3, 0, 7]) / 11
    t.testing.assert_close(
        influence, expected, atol=1e-5, rtol=0,
        msg="Influence counts every path: normalise |A| by row, then sum metric row x A_hat^k over k.",
    )
    print("All tests in `test_node_influence` passed!")


def test_prune_graph(prune_graph: Callable, Graph) -> None:
    graph = toy_graph(Graph)
    assert prune_graph(graph, 0.8).tolist() == [0, 2], "At 0.8, f2 (8/16) and f0 (6/16) are needed."
    assert prune_graph(graph, 0.5).tolist() == [2], "At 0.5, f2 alone reaches half of the feature influence."
    assert prune_graph(graph, 1.0).tolist() == [0, 1, 2], "At 1.0, every feature is kept."
    print("All tests in `test_prune_graph` passed!")


def test_error_node_share(error_node_share: Callable, Graph) -> None:
    graph = toy_graph(Graph)
    t.testing.assert_close(error_node_share(graph, t.tensor([0, 2])), 4 / 25, atol=1e-5, rtol=0,
                           msg="error / (error + kept features + embeddings), all from node_influence.")
    t.testing.assert_close(error_node_share(graph, t.tensor([2])), 4 / 19, atol=1e-5, rtol=0,
                           msg="Pruning harder removes kept-feature influence from the denominator only.")
    print("All tests in `test_error_node_share` passed!")


def test_group_supernodes(group_supernodes: Callable, Graph) -> None:
    graph = toy_graph(Graph)
    groups = group_supernodes(graph, t.tensor([0, 1, 2]))
    assert groups == {(0, 1): [0, 1], (1, 1): [2]}, "Group kept features by (layer, position)."
    assert list(group_supernodes(graph, t.tensor([2, 0]))) == [(0, 1), (1, 1)], "Keys must be sorted."
    print("All tests in `test_group_supernodes` passed!")


def test_predicted_effect(predicted_effect: Callable, Graph) -> None:
    graph = toy_graph(Graph)
    everything = t.tensor([0, 1, 2])
    t.testing.assert_close(
        predicted_effect(graph, everything, [0]), -1.5, atol=1e-5, rtol=0,
        msg="Removing f0 lowers f2's pre-activation by 1.0, half its activation of 2.0: -0.5 direct, -1.0 via f2.",
    )
    t.testing.assert_close(predicted_effect(graph, everything, [2]), -2.0, atol=1e-5, rtol=0)
    t.testing.assert_close(
        predicted_effect(graph, t.tensor([0, 1]), [0]), -0.5, atol=1e-5, rtol=0,
        msg="A feature outside the pruned graph is held fixed, so nothing propagates through it.",
    )
    t.testing.assert_close(
        predicted_effect(graph, everything, [0], propagate=False), -0.5, atol=1e-5, rtol=0,
        msg="propagate=False keeps only the removed features' direct edges to the metric.",
    )
    print("All tests in `test_predicted_effect` passed!")
