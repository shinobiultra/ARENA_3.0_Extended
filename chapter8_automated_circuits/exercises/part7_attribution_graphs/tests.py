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


def toy_chain_graph(Graph) -> object:
    """A second hand-built graph: 3 layers, with inhibitory edges and a feature that reacts to another reaction.

    Features f0, f1 (layer 0), f2 (layer 1) and f3 (layer 2), all at position 1. f1 inhibits f2, and f0 inhibits f3.
    """
    A = t.zeros(5, 4 + 6 + 2)
    A[2, 0], A[2, 1] = 1.0, -2.0  # f0 and f1 -> f2
    A[3, 0], A[3, 2] = -1.0, 2.0  # f0 and f2 -> f3
    A[4, 0], A[4, 1], A[4, 2], A[4, 3] = 0.5, 1.0, 1.5, 3.0  # f0, f1, f2 and f3 -> metric
    return Graph(
        tokens=t.zeros(1, 2, dtype=t.long),
        token_strs=["<bos>", "x"],
        feat_layer=t.tensor([0, 0, 1, 2]),
        feat_pos=t.tensor([1, 1, 1, 1]),
        feat_id=t.tensor([5, 7, 3, 9]),
        feat_act=t.tensor([1.0, 2.0, 2.0, 4.0]),
        adjacency=A,
        n_layers=3,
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
    padded = [*path[:2], (0, 4), *path[2:]]
    t.testing.assert_close(
        minimality(circuit, padded), 0.0, atol=1e-6, rtol=0,
        msg="A dead-end edge costs nothing to remove, wherever it is in the list, so the padded circuit's minimality is 0.",
    )
    t.testing.assert_close(faithfulness(circuit, padded), faithfulness(circuit, path), atol=1e-6, rtol=0)
    with_shortcut = [(2, 6), *path]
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
    pruned = group_supernodes(graph, t.tensor([2, 0]))
    assert list(pruned) == [(0, 1), (1, 1)], "Keys must be sorted."
    assert pruned == {(0, 1): [0], (1, 1): [2]}, "Feature 1 isn't in `keep`, so it can't be in a supernode."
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
    chain, everything = toy_chain_graph(Graph), t.tensor([0, 1, 2, 3])
    t.testing.assert_close(
        predicted_effect(chain, everything, [1]), 2.0, atol=1e-5, rtol=0,
        msg="f1 inhibits f2 (a negative edge), so removing f1 makes f2 stronger, and f2 then makes f3 stronger.",
    )
    t.testing.assert_close(
        predicted_effect(chain, everything, [0, 1]), 0.75, atol=1e-5, rtol=0,
        msg="Remove every feature of the set, and let later layers react to earlier reactions as well: go layer by layer.",
    )
    t.testing.assert_close(
        predicted_effect(chain, everything, [0, 2]), -2.75, atol=1e-5, rtol=0,
        msg="A removed feature stays removed (-1), whatever happens to its inputs.",
    )
    print("All tests in `test_predicted_effect` passed!")


def tiny_model_and_graph(Graph, Transcoder):
    """A random 3-layer transformer, random transcoders, and a graph of three features in it."""
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    cfg = HookedTransformerConfig(
        n_layers=3, d_model=16, n_ctx=8, d_head=8, n_heads=2, d_mlp=32, d_vocab=20, act_fn="gelu",
        normalization_type="LN", seed=0, device="cpu",
    )
    model = HookedTransformer(cfg)
    gen = t.Generator().manual_seed(0)
    rand = lambda *shape, scale=1.0: scale * t.randn(*shape, generator=gen)
    transcoders = [Transcoder(rand(16, 24), rand(24), rand(24, 16, scale=0.3), rand(16, scale=0.1)) for _ in range(3)]
    graph = Graph(
        tokens=t.tensor([[0, 5, 9, 3, 7]]),
        token_strs=["<bos>", "a", "b", "c", "d"],
        feat_layer=t.tensor([0, 0, 2]),
        feat_pos=t.tensor([2, 2, 4]),
        feat_id=t.tensor([4, 11, 6]),
        feat_act=t.tensor([2.0, 1.5, 3.0]),
        adjacency=t.zeros(4, 3 + 15 + 5),
        n_layers=3,
        n_pos=5,
        metric_value=0.0,
    )
    metric = lambda logits: logits[:, -1, 3] - logits[:, -1, 5]
    with t.no_grad():
        graph.metric_value = float(metric(model(graph.tokens)))
    return model, transcoders, graph, metric


def test_real_effect(real_effect: Callable, Graph, Transcoder) -> None:
    model, transcoders, graph, metric = tiny_model_and_graph(Graph, Transcoder)
    with t.no_grad():
        clean_logits, cache = model.run_with_cache(graph.tokens)
        clean = metric(clean_logits)

        def restart_after_layer_0(dose: float, freeze: tuple[str, ...] = ()) -> t.Tensor:
            """The oracle: edit the residual stream after layer 0 by hand, and run only layers 1 and 2 on it."""
            resid = cache["blocks.0.hook_resid_post"].clone()
            resid[0, 2] -= dose * (2.0 * transcoders[0].W_dec[4] + 1.5 * transcoders[0].W_dec[11])
            names = [n for n in cache if freeze and n.endswith(freeze) and not n.startswith("blocks.0.")]
            hooks = [(n, lambda act, hook: cache[hook.name]) for n in names]
            return metric(model.run_with_hooks(resid, start_at_layer=1, fwd_hooks=hooks)) - clean

        def last_layer(frozen_scale: bool) -> t.Tensor:
            """Removing the layer-2 feature: only the final LayerNorm and the unembedding come after it."""
            resid = cache["blocks.2.hook_resid_post"][:, -1] - 3.0 * transcoders[2].W_dec[6]
            resid = resid - resid.mean(-1, keepdim=True)
            scale = cache["ln_final.hook_scale"][:, -1] if frozen_scale else resid.pow(2).mean(-1, keepdim=True).sqrt()
            logits = (resid / scale * model.ln_final.w + model.ln_final.b) @ model.W_U + model.b_U
            return logits[:, 3] - logits[:, 5] - clean

        args = (model, transcoders, graph)
        close = lambda actual, expected, msg: t.testing.assert_close(
            t.as_tensor(actual).detach().float().reshape(-1), expected.reshape(-1), atol=2e-4, rtol=1e-3,
            msg=lambda default: f"{msg}\n{default}",
        )
        both = real_effect(*args, [[0, 1], [2]], metric)
        assert t.as_tensor(both).shape == (2,), "Return one number per set, shape (len(remove_sets),)."
        close(both[:1], restart_after_layer_0(1.0),
              "Removing layer-0 features: subtract feat_act * W_dec from that layer's MLP output, at the features' "
              "position only, and let the model's own later layers (not the transcoders) respond.")
        close(both[1:], last_layer(False), "Each set belongs to its own copy of the prompt in the batch.")
        close(real_effect(*args, [[0, 1]], metric, freeze=("hook_pattern",)), restart_after_layer_0(1.0, ("hook_pattern",)),
              "With freeze=('hook_pattern',), every attention pattern should stay at its clean value.")
        close(real_effect(*args, [[2]], metric, freeze=("hook_pattern", "hook_scale")), last_layer(True),
              "With 'hook_scale' in freeze, every LayerNorm scale (the final one too) should stay at its clean value.")
        for freeze in [("hook_scale",), ("hook_pattern", "hook_scale")]:
            close(real_effect(*args, [[0, 1]], metric, freeze=freeze), restart_after_layer_0(1.0, freeze),
                  f"With freeze={freeze}, hold every hook with such a name, in every layer after the removed features.")
        close(real_effect(*args, [[0, 1]], metric, dose=0.25), restart_after_layer_0(0.25),
              "`dose` scales the vector you subtract, not the effect you return.")
        doses = real_effect(*args, [[0, 1], [0, 1]], metric, dose=[1.0, -0.5])
        close(doses, t.cat([restart_after_layer_0(1.0), restart_after_layer_0(-0.5)]),
              "`dose` can also be a list with one number per set.")
    print("All tests in `test_real_effect` passed!")


def test_matched_control(matched_control: Callable, Graph) -> None:
    #              supernode   same site          same layer, other position   other layer
    act = t.tensor([5.0, 1.0,  4.0, 1.2, 0.1, 3.0,  5.0, 1.0,                  5.0, 1.0, 2.0])
    layer = t.tensor([1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2])
    pos = t.tensor([3, 3, 3, 3, 3, 3, 2, 2, 3, 3, 3])
    n = len(act)
    graph = Graph(t.zeros(1, 4, dtype=t.long), ["", "a", "b", "c"], layer, pos, t.arange(n), act, t.zeros(n + 1, n), 3, 4, 0.0)
    groups = {(1, 3): [0, 1], (2, 3): [8, 9]}
    controls = matched_control(graph, groups)
    assert set(controls) == set(groups), "Return one entry per supernode, with the same keys as `groups`."
    assert controls[(2, 3)] is None, "Only one other feature sits at layer 2, position 3: too few to match, so None."
    chosen = controls[(1, 3)]
    assert len(chosen) == len(set(chosen)) == 2, "The control needs as many features as the supernode, each used once."
    assert not set(chosen) & {0, 1}, "The control can't contain the supernode's own features."
    assert not set(chosen) & {6, 7}, "Features 6 and 7 have the same activations but sit at another position."
    assert not set(chosen) & {8, 9, 10}, "Features 8 to 10 are in another layer."
    assert sorted(chosen) == [2, 3], "Match on activation: 5.0 is nearest to 4.0, and 1.0 is nearest to 1.2."
    twins = matched_control(graph, {(1, 3): [0, 2]})[(1, 3)]
    assert sorted(twins) == [3, 5], "5.0 takes 3.0, so 4.0 has to take the next nearest, 1.2: no feature is used twice."
    print("All tests in `test_matched_control` passed!")


def test_agreement_shift(agreement_shift: Callable) -> None:
    gen = t.Generator().manual_seed(1)
    n = 40
    predicted = t.randn(n, generator=gen)
    noise = t.randn(n, generator=gen)
    free = predicted + 1.5 * noise
    frozen = predicted + 1.4 * noise
    r = lambda x, y: float(t.corrcoef(t.stack([x, y]))[0, 1])
    r_free, r_frozen, (lo, hi) = agreement_shift(predicted, free, frozen)
    t.testing.assert_close(r_free, r(predicted, free), atol=1e-4, rtol=0, msg="r_free = corr(predicted, free) on all supernodes.")
    t.testing.assert_close(r_frozen, r(predicted, frozen), atol=1e-4, rtol=0, msg="r_frozen = corr(predicted, frozen).")
    assert lo <= r_frozen - r_free <= hi, "The interval is for r_frozen - r_free, in that order."
    shifts = []
    for _ in range(2000):
        idx = t.randint(n, (n,), generator=gen)
        shifts.append(r(predicted[idx], frozen[idx]) - r(predicted[idx], free[idx]))
    expected = t.quantile(t.tensor(shifts), t.tensor([0.025, 0.975])).tolist()
    message = (
        f"Expected an interval near [{expected[0]:.3f}, {expected[1]:.3f}], got [{lo:.3f}, {hi:.3f}]. Use the same resampled "
        "supernodes for both correlations, and take the 2.5% and 97.5% quantiles of the difference."
    )
    assert abs(lo - expected[0]) < 0.01 and abs(hi - expected[1]) < 0.01, message
    other = predicted + 1.4 * t.randn(n, generator=gen)  # unrelated noise: the interval is wide
    _, _, (lo, hi) = agreement_shift(predicted, free, other)
    idx = t.randint(n, (20000, n), generator=gen)
    centred = lambda x: x - x.mean(-1, keepdim=True)
    corr = lambda x, y: t.cosine_similarity(centred(x[idx]), centred(y[idx]), dim=-1)
    expected = t.quantile(corr(predicted, other) - corr(predicted, free), t.tensor([0.025, 0.975])).tolist()
    message = f"Expected a 95% interval near [{expected[0]:.2f}, {expected[1]:.2f}], got [{lo:.2f}, {hi:.2f}]."
    assert abs(lo - expected[0]) < 0.03 and abs(hi - expected[1]) < 0.03, message
    print("All tests in `test_agreement_shift` passed!")


def test_leave_one_layer_out(leave_one_layer_out: Callable) -> None:
    gen = t.Generator().manual_seed(2)
    layers = [3, 0, 0, 5, 3, 0, 5, 3, 5, 5, 3, 0]  # not sorted, not equally many, and layers 1, 2 and 4 are missing
    keys = [(layer, pos) for pos, layer in enumerate(layers)]
    predicted = t.randn(len(keys), generator=gen) + 2.0
    measured = predicted + t.randn(len(keys), generator=gen)
    before = predicted.clone(), measured.clone()
    out = leave_one_layer_out(keys, predicted, measured)
    assert list(out) == [0, 3, 5], "Return one entry per layer that has supernodes, sorted by layer."
    for layer, value in out.items():
        rest = [i for i, (other, _) in enumerate(keys) if other != layer]
        expected = t.corrcoef(t.stack([predicted[rest], measured[rest]]))[0, 1]
        t.testing.assert_close(
            float(value), float(expected), atol=1e-4, rtol=0,
            msg=f"Entry {layer}: correlate over every supernode that is *not* at layer {layer}, and take the others out "
            "altogether (setting them to 0 leaves them in as points at the origin).",
        )
    assert t.equal(before[0], predicted) and t.equal(before[1], measured), "Don't change the inputs in place."
    print("All tests in `test_leave_one_layer_out` passed!")
