"""Tests for [8.7] Circuit Tracing with Attribution Graphs."""

from __future__ import annotations

import dataclasses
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
    n = 6  # a chain through six layers: the metric reads only f5, f5 reads only f4, ..., and f0 reads the embedding
    A = t.zeros(n + 1, n + n + 1)
    A[0, -1] = 3.0
    A[range(1, n + 1), range(n)] = t.tensor([2.0, -1.0, 0.5, 4.0, -3.0, 1.5])
    chain = Graph(t.zeros(1, 1, dtype=t.long), ["x"], t.arange(n), t.zeros(n, dtype=t.long), t.arange(n), t.ones(n), A, n, 1, 1.0)
    t.testing.assert_close(
        node_influence(chain), t.cat([t.ones(n), t.zeros(n), t.ones(1)]), atol=1e-5, rtol=0,
        msg="On a chain through 6 layers, all the credit passes through every feature on its way to the embedding. "
        "Does your series have enough terms? It needs m plus one per layer, so 7 here and 13 for GPT-2 Small.",
    )
    print("All tests in `test_node_influence` passed!")


def test_prune_graph(prune_graph: Callable, Graph) -> None:
    graph = toy_graph(Graph)
    assert prune_graph(graph, 0.8).tolist() == [0, 2], "At 0.8, f2 (8/16) and f0 (6/16) are needed."
    assert prune_graph(graph, 0.5).tolist() == [2], "At 0.5, f2 alone reaches half of the feature influence."
    assert prune_graph(graph, 0.6).tolist() == [0, 2], (
        "At 0.6, f2 alone (8/16) isn't enough. `node_frac` is a share of the influence, not of the number of features."
    )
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
    spread = dataclasses.replace(graph, feat_pos=t.tensor([1, 0, 0]))
    assert group_supernodes(spread, t.tensor([0, 1, 2])) == {(0, 0): [1], (0, 1): [0], (1, 0): [2]}, (
        "Each feature belongs to its own token position, not to the last one."
    )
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
    t.testing.assert_close(
        predicted_effect(chain, t.tensor([0, 1, 3]), [0]), 0.25, atol=1e-5, rtol=0,
        msg="f2 is pruned here and sits between f0 and f3. Hold it fixed: f3 may react to f0's direct edge only.",
    )
    strong = toy_chain_graph(Graph)
    strong.adjacency[2, 0], strong.adjacency[2, 1] = 5.0, -6.0  # removing f0 or f1 now moves f2 by more than its activation
    t.testing.assert_close(
        predicted_effect(strong, everything, [0]), -7.25, atol=1e-5, rtol=0,
        msg="Without the floor, the rule is linear: f2's relative change is -2.5 here, and it's passed on as it is.",
    )
    t.testing.assert_close(
        predicted_effect(strong, everything, [0], floor=True), -2.75, atol=1e-5, rtol=0,
        msg="With floor=True, f2 stops at -1, and f3 has to react to that -1 (apply the floor before the next layer).",
    )
    t.testing.assert_close(
        predicted_effect(strong, everything, [1], floor=True), 8.0, atol=1e-5, rtol=0,
        msg="The floor is one-sided: a feature can grow by more than its own size.",
    )
    print("All tests in `test_predicted_effect` passed!")


def tiny_model_and_graph(Graph, Transcoder):
    """A random 3-layer transformer, random transcoders, and a graph of three features that are active in it."""
    from transformer_lens import TransformerBridge, TransformerBridgeConfig

    cfg = TransformerBridgeConfig(
        n_layers=3, d_model=16, n_ctx=8, d_head=8, n_heads=2, d_mlp=32, d_vocab=20, act_fn="gelu",
        normalization_type="LN", seed=0, device="cpu",
    )
    model = TransformerBridge.boot_native(cfg)
    # Keep the original synthetic draw order and scales. Native output projections otherwise shrink by 1/sqrt(2L).
    generator = t.Generator().manual_seed(cfg.seed)
    weights = [model.W_E, model.W_pos]
    for block in model.blocks:
        attn = block.attn
        weights.extend((attn.W_Q, attn.W_O, attn.W_K, attn.W_V, block.mlp.W_in, block.mlp.W_out))
    with t.no_grad():
        for weight in [*weights, model.W_U]:
            weight.copy_(t.empty(weight.shape).normal_(std=cfg.initializer_range, generator=generator))
    gen = t.Generator().manual_seed(0)
    rand = lambda *shape, scale=1.0: scale * t.randn(*shape, generator=gen)
    transcoders = [Transcoder(rand(16, 24), rand(24), rand(24, 16, scale=0.3), rand(16, scale=0.1)) for _ in range(3)]
    tokens = t.tensor([[0, 5, 9, 3, 7]])
    with t.no_grad():
        _, cache = model.run_with_cache(tokens)
        acts = [t.relu(cache[f"blocks.{n}.ln2.hook_normalized"][0] @ tc.W_enc + tc.b_enc) for n, tc in enumerate(transcoders)]
    strongest = [acts[0][2].topk(2), acts[2][4].topk(1)]
    graph = Graph(
        tokens=tokens,
        token_strs=["<bos>", "a", "b", "c", "d"],
        feat_layer=t.tensor([0, 0, 2]),
        feat_pos=t.tensor([2, 2, 4]),
        feat_id=t.cat([top.indices for top in strongest]),
        feat_act=t.cat([top.values for top in strongest]),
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
            resid[0, 2] -= dose * graph.feat_act[:2] @ transcoders[0].W_dec[graph.feat_id[:2]]
            names = [n for n in cache if freeze and n.endswith(freeze) and not n.startswith("blocks.0.")]
            hooks = [(n, lambda act, hook: cache[hook.name]) for n in names]
            return metric(model.run_with_hooks(resid, start_at_layer=1, fwd_hooks=hooks)) - clean

        def last_layer(frozen_scale: bool) -> t.Tensor:
            """Removing the layer-2 feature: only the final LayerNorm and the unembedding come after it."""
            resid = cache["blocks.2.hook_resid_post"][:, -1] - graph.feat_act[2] * transcoders[2].W_dec[graph.feat_id[2]]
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
        close(real_effect(*args, [[0, 1], [2]], metric, freeze=("hook_pattern", "hook_scale")),
              t.cat([restart_after_layer_0(1.0, ("hook_pattern", "hook_scale")), last_layer(True)]),
              "With several sets and something frozen, each set still belongs to its own copy of the prompt.")
        resid = cache["blocks.0.hook_resid_post"].clone()
        resid[0, 2] -= graph.feat_act[:2] @ transcoders[0].W_dec[graph.feat_id[:2]]
        late = graph.feat_act[2] * transcoders[2].W_dec[graph.feat_id[2]]
        remove_late = lambda act, hook: t.cat([act[:, :-1], act[:, -1:] - late], dim=1)
        two_sites = metric(model.run_with_hooks(resid, start_at_layer=1, fwd_hooks=[("blocks.2.hook_mlp_out", remove_late)])) - clean
        close(real_effect(*args, [[0, 1, 2]], metric), two_sites,
              "A set can span layers and positions: subtract each feature's write at its own layer and position.")
        # the same graph, but feature 1 is now the strongest one at the next position of layer 0
        tc = transcoders[0]
        top = t.relu(cache["blocks.0.ln2.hook_normalized"][0, 3] @ tc.W_enc + tc.b_enc).max(0)
        spread = dataclasses.replace(graph, feat_pos=t.tensor([2, 3, 4]), feat_id=graph.feat_id.clone(), feat_act=graph.feat_act.clone())
        spread.feat_id[1], spread.feat_act[1] = top.indices, top.values
        resid = cache["blocks.0.hook_resid_post"].clone()
        for i, pos in [(0, 2), (1, 3)]:
            resid[0, pos] -= spread.feat_act[i] * tc.W_dec[spread.feat_id[i]]
        close(real_effect(model, transcoders, spread, [[0, 1]], metric), metric(model(resid, start_at_layer=1)) - clean,
              "Two features of one layer can sit at different positions: subtract each write at its own position.")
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
    act = t.tensor([4.0, 5.0,  4.4, 3.5, 5.9])  # the supernode's features, weakest first, then three candidates
    site = t.zeros(5, dtype=t.long)
    graph = Graph(t.zeros(1, 1, dtype=t.long), ["x"], site, site, t.arange(5), act, t.zeros(6, 5), 1, 1, 0.0)
    chosen = matched_control(graph, {(0, 0): [0, 1]})[(0, 0)]
    assert sorted(chosen) == [2, 3], (
        "Go from the largest activation to the smallest, whatever order the supernode lists them in: 5.0 takes 4.4, then 4.0 takes 3.5."
    )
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


def test_kept_by_layer(kept_by_layer: Callable) -> None:
    gen = t.Generator().manual_seed(3)
    layers = [3, 0, 0, 5, 3, 0, 5, 3, 5, 5, 3, 0]  # not sorted, and layers 1, 2 and 4 are missing
    keys = [(layer, pos) for pos, layer in enumerate(layers)]
    predicted = 2 * t.randn(len(keys), generator=gen)
    measured = 0.7 * predicted + 0.3 * t.randn(len(keys), generator=gen)
    kept = kept_by_layer(keys, predicted, measured)
    assert list(kept) == [0, 3, 5], "Return one entry per layer that has supernodes, sorted by layer."
    for layer, value in kept.items():
        here = t.tensor([other == layer for other in layers])
        fit = t.linalg.lstsq(predicted[here][:, None], measured[here][:, None]).solution.item()
        t.testing.assert_close(
            float(value), fit, atol=1e-4, rtol=0,
            msg=f"Entry {layer}: the slope of measured on predicted, over the supernodes *at* layer {layer} (`slope` does the fit).",
        )
    flipped = kept_by_layer([(0, 0), (0, 1)], t.tensor([1.0, -1.0]), t.tensor([1.0, 1.0]))[0]
    t.testing.assert_close(
        float(flipped), 0.0, atol=1e-5, rtol=0,
        msg="Keep the signs: predictions [1, -1] with effects [1, 1] have a slope of 0, one promise kept and one reversed.",
    )
    print("All tests in `test_kept_by_layer` passed!")


def test_put_back(put_back: Callable, replacement_hooks: Callable, Graph, Transcoder) -> None:
    model, transcoders, graph, metric = tiny_model_and_graph(Graph, Transcoder)
    frozen, dose = ("hook_pattern", "hook_scale"), 0.02
    predicted = t.tensor([1.0, -0.5])
    sets = [[0], [1]]

    def by_hand(stand_ins: list[int]) -> float:
        """Transcoders at `stand_ins`, GPT-2's own MLPs elsewhere: subtract each write after layer 0 and fit the slope."""
        with t.no_grad():
            _, cache = model.run_with_cache(graph.tokens)
            hold = [(n, lambda act, hook: cache[hook.name].expand_as(act)) for n in cache if n.endswith(frozen)]
            writes = dose * graph.feat_act[:2, None] * transcoders[0].W_dec[graph.feat_id[:2]]
            subtract = lambda act, hook: t.cat([act[:, :2], act[:, 2:3] - writes[:, None], act[:, 3:]], dim=1)
            swaps = replacement_hooks(model, transcoders, graph, stand_ins)
            out = metric(model.run_with_hooks(graph.tokens.expand(2, -1), fwd_hooks=[*swaps, ("blocks.0.hook_mlp_out", subtract), *hold]))
            measured = (out - metric(model(graph.tokens))) / dose
        return float((predicted * measured).sum() / (predicted**2).sum())

    expected = {order: [by_hand([n for n in range(3) if n not in order[:k]]) for k in range(len(order) + 1)] for order in [(1, 2), (2, 1), (2,)]}
    for order, slopes in expected.items():
        got = put_back(model, transcoders, graph, sets, predicted, metric, list(order), dose)
        assert len(got) == len(order) + 1, "Return one slope before any swap, and one after each layer in `order`."
        t.testing.assert_close(
            t.tensor([float(x) for x in got]), t.tensor(slopes), atol=2e-3, rtol=2e-2,
            msg=lambda default: f"order={list(order)}: start with transcoders in every layer, then give one more layer its own MLP back "
            f"at each step, and keep the earlier ones. Freeze attention and LayerNorm, and divide by the dose.\n{default}",
        )
    print("All tests in `test_put_back` passed!")
