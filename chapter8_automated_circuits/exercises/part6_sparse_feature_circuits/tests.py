"""Tests for 8.6. Each test takes the learner's function and checks it on small cases with known answers."""

from types import SimpleNamespace

import torch as t

# ---------------------------------------------------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------------------------------------------------


def _tanh_readout(receivers, scale=1.0):
    return (t.tensor([1.0, -1.0]) * t.tanh(scale * receivers)).sum(-1)


def test_exact_edge_patch_scores(fn):
    # Two sources, two receivers. Edge (0, 0) matters; source 1 is identical in both runs.
    edges = t.tensor([[2.0, 0.0], [0.5, 1.0]])
    clean, corrupt = t.tensor([1.0, 1.0]), t.tensor([0.0, 1.0])
    scores = fn(clean, corrupt, edges, _tanh_readout)
    clean_value = _tanh_readout(clean @ edges)
    patched = _tanh_readout(t.tensor([2.5 - 2.0, 1.0]))
    assert scores.shape == (2, 2)
    assert abs(scores[0, 0] - (clean_value - patched)) < 1e-6, "patch one edge's contribution, not the whole source"
    assert scores[0, 1] == 0 and scores[1, 0] == 0 and scores[1, 1] == 0, "an edge with no change scores 0"
    # Patching only edge (0, 1) when it carries no weight changes nothing, even though source 0 differs.
    scores_scaled = fn(clean, corrupt, edges, lambda r: _tanh_readout(r, 4.0))
    assert (
        abs(scores_scaled[0, 0] - (_tanh_readout(t.tensor([2.5, 1.0]), 4.0) - _tanh_readout(t.tensor([0.5, 1.0]), 4.0)))
        < 1e-6
    )
    # Both inputs of receiver 0 change. A single patch moves it from 2 to 1, giving a drop of 4 - 1.
    edges = t.tensor([[1.0, 2.0], [1.0, 0.0]])
    scores = fn(t.ones(2), t.zeros(2), edges, lambda r: r[..., 0].square() - r[..., 1])
    assert t.allclose(scores, t.tensor([[3.0, -2.0], [3.0, 0.0]])), "patch one edge, preserving other inputs"
    # Source 1 increases by one under the patch. Its two outgoing edges add 3 and 4 to different receivers.
    edges = t.tensor([[-2.0, 1.0], [3.0, 4.0]])
    scores = fn(t.tensor([1.0, 0.0]), t.tensor([0.0, 1.0]), edges, lambda r: r[..., 0] - r[..., 1])
    assert t.allclose(scores, t.tensor([[-2.0, -1.0], [-3.0, 4.0]])), "keep the sign when a source rises under a patch"
    print("All tests in test_exact_edge_patch_scores passed!")


def test_edge_scores_ig(fn):
    edges = t.tensor([[2.0, 0.0], [0.5, 1.0]])
    clean, corrupt = t.tensor([1.0, 1.0]), t.tensor([0.0, 1.0])
    # A linear readout: gradient is constant, so any number of steps gives the exact answer.
    linear = lambda r: (t.tensor([1.0, -1.0]) * r).sum(-1)  # noqa: E731
    for steps in (1, 5):
        out = fn(clean, corrupt, edges, linear, steps)
        assert t.allclose(out, t.tensor([[2.0, 0.0], [0.0, 0.0]]), atol=1e-6), "linear readout: score = weight * delta"
        reverse = fn(corrupt, clean, edges, linear, steps)
        assert t.allclose(reverse, -out, atol=1e-6), "swapping the runs reverses the signed scores for a linear metric"
    # One step is the gradient at the clean point (EAP).
    r_clean = (clean @ edges).requires_grad_(True)
    _tanh_readout(r_clean).backward()
    eap = fn(clean, corrupt, edges, _tanh_readout, 1)
    assert abs(eap[0, 0] - 2.0 * r_clean.grad[0]) < 1e-6, "with one step, take the gradient at the clean point"
    # Many steps converge to the exact patch on this edge, whose receiver has no other changing input.
    exact = _tanh_readout(clean @ edges) - _tanh_readout(t.tensor([0.5, 1.0]))
    assert abs(fn(clean, corrupt, edges, _tanh_readout, 2000)[0, 0] - exact) < 3e-3
    # Two right endpoints along the joint path give r = 1 and 2, hence gradients 2 and 4.
    both = fn(t.ones(2), t.zeros(2), t.ones(2, 1), lambda r: r.square().sum(-1), 2)
    assert both.shape == (2, 1) and t.allclose(both, t.full_like(both, 3.0)), (
        "average at k / steps along the joint path, including the clean endpoint"
    )
    print("All tests in test_edge_scores_ig passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------------------------------------------------


def _fake_sae(d_model=4, d_sae=6, seed=0):
    generator = t.Generator().manual_seed(seed)
    W_enc = t.randn(d_model, d_sae, generator=generator)
    W_dec = t.randn(d_sae, d_model, generator=generator)
    b_enc = t.randn(d_sae, generator=generator) * 0.1
    return SimpleNamespace(
        W_dec=W_dec,
        encode=lambda x: t.relu(x @ W_enc + b_enc),
        decode=lambda f: f @ W_dec,
    )


def test_sae_nodes_with_error(fn):
    sae = _fake_sae()
    resid = t.randn(3, 5, 4, generator=t.Generator().manual_seed(1))
    features, error = fn(sae, resid)
    assert features.shape == (3, 5, 6) and error.shape == resid.shape
    assert t.allclose(features, sae.encode(resid)), "return the encoder activations, even if the error closes the gap"
    assert t.allclose(sae.decode(features) + error, resid, atol=1e-5), (
        "decoded features plus the error must be the residual"
    )
    assert (features >= 0).all()
    zero_sae = SimpleNamespace(encode=lambda x: t.zeros(*x.shape[:-1], 6), decode=lambda f: t.zeros(*f.shape[:-1], 4))
    _, e0 = fn(zero_sae, resid)
    assert t.allclose(e0, resid), "an SAE that reconstructs nothing puts everything in the error node"
    print("All tests in test_sae_nodes_with_error passed!")


def test_layer_node_scores(fn):
    sae = _fake_sae()
    generator = t.Generator().manual_seed(2)
    clean = t.randn(2, 3, 4, generator=generator)
    corrupt = t.randn(2, 3, 4, generator=generator)
    grad = t.randn(2, 3, 4, generator=generator)
    feature_scores, error_scores = fn(sae, clean, corrupt, grad)
    assert feature_scores.shape == (3, 6) and error_scores.shape == (3,), "average over prompts, keep positions"
    f_c, e_c = sae.encode(clean), clean - sae.decode(sae.encode(clean))
    f_k, e_k = sae.encode(corrupt), corrupt - sae.decode(sae.encode(corrupt))
    # Completeness: scores of every feature plus the error add up to the change in the residual dotted with the gradient.
    total = ((clean - corrupt) * grad).sum(-1).mean(0)
    assert t.allclose(feature_scores.sum(-1) + error_scores, total, atol=1e-4), (
        "nodes must add up to the residual's effect"
    )
    for i, row in enumerate(sae.W_dec):
        contribution = (f_c - f_k)[..., i, None] * row
        expected = (contribution * grad).sum(-1).mean(0)
        assert t.allclose(feature_scores[:, i], expected, atol=1e-5), f"check decoder row {i} and the batch average"
    assert t.allclose(error_scores, ((e_c - e_k) * grad).sum(-1).mean(0), atol=1e-5), "check the signed error change"
    print("All tests in test_layer_node_scores passed!")


def test_skip_edge_scores(fn):
    delta_up = t.tensor([[1.0, 2.0], [3.0, 0.0]])
    W_dec_up = t.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    W_enc_down = t.tensor([[2.0, 0.0], [0.0, 1.0], [0.0, 3.0]])
    gate = t.tensor([[1.0, 1.0], [0.0, 1.0]])
    grad_down = t.tensor([[1.0, 2.0], [5.0, 1.0]])
    out = fn(delta_up, W_dec_up, W_enc_down, gate, grad_down)
    assert out.shape == (2, 2)
    # weights = [[2, 0], [0, 4]]. Prompt 0: delta * weights * (gate*grad) = [[2, 0], [0, 4*2*2]]; prompt 1: [[6*0, 0], [0, 0]].
    expected = t.tensor([[1.0, 0.0], [0.0, 8.0]])
    assert t.allclose(out, expected, atol=1e-6), f"expected {expected.tolist()}, got {out.tolist()}"
    assert fn(delta_up, W_dec_up, W_enc_down, t.zeros(2, 2), grad_down).abs().sum() == 0, "inactive targets get no edge"
    # Two sources, three targets. Off-diagonal projections matter even when the last gate is closed.
    out = fn(
        t.tensor([[1.0, -1.0]]),
        t.tensor([[1.0, 2.0], [0.0, -1.0]]),
        t.tensor([[1.0, 2.0, -1.0], [2.0, -1.0, 1.0]]),
        t.tensor([[1.0, 1.0, 0.0]]),
        t.tensor([[2.0, -1.0, 3.0]]),
    )
    assert out.shape == (2, 3) and t.allclose(out, t.tensor([[10.0, 0.0, 0.0], [4.0, 1.0, 0.0]])), (
        "keep the sign and return one row per source, one column per target"
    )
    print("All tests in test_skip_edge_scores passed!")


def test_threshold_feature_graph(fn):
    feature_scores = [
        t.tensor([[0.5, -2.0, 0.0], [0.1, 0.0, 3.0]]),
        t.tensor([[-1.0, 0.0, 1.1], [1.0, -0.9, 0.0]]),
    ]
    error_scores = t.tensor([[0.2, -1.5], [1.0, 0.2]])
    masks, error_mask = fn(feature_scores, error_scores, 1.0)
    assert len(masks) == 2, "return one feature mask for each layer"
    assert all(mask.dtype == error_mask.dtype == t.bool for mask in masks), "both kinds of mask must be boolean"
    assert masks[0].tolist() == [[False, True, False], [False, False, True]], "keep |score| >= tau, negatives too"
    assert masks[1].tolist() == [[True, False, True], [True, False, False]], "apply the threshold to each layer's scores"
    assert error_mask.tolist() == [[False, True], [True, False]], "keep every layer and position for error nodes"
    masks, _ = fn(feature_scores, error_scores, 0.5)
    assert masks[0][0, 0], "a score equal to tau is kept"
    _, error_mask = fn(feature_scores, error_scores, 1.5)
    assert error_mask[0, 1], "the lower bound is inclusive for absolute error-node scores too"
    assert fn(feature_scores, error_scores, 100.0)[0][0].sum() == 0
    print("All tests in test_threshold_feature_graph passed!")


def test_restrict_to_graph(fn):
    sae = _fake_sae()
    generator = t.Generator().manual_seed(3)
    resid = t.randn(2, 3, 4, generator=generator)
    corrupt = t.randn(2, 3, 4, generator=generator)
    f_r = sae.encode(resid)
    e_r = resid - sae.decode(f_r)
    f_k = sae.encode(corrupt)
    e_k = corrupt - sae.decode(f_k)
    everything = t.ones(3, 6, dtype=t.bool)
    all_err = t.ones(3, dtype=t.bool)
    assert t.allclose(fn(sae, resid, everything, all_err, f_k, e_k), resid, atol=1e-5), "the full graph is the identity"
    nothing, no_err = t.zeros(3, 6, dtype=t.bool), t.zeros(3, dtype=t.bool)
    assert t.allclose(fn(sae, resid, nothing, no_err, f_k, e_k), corrupt, atol=1e-5), (
        "the empty graph is the corrupt run"
    )
    keep = t.zeros(3, 6, dtype=t.bool)
    keep[1, 2] = True
    out = fn(sae, resid, keep, no_err, f_k, e_k)
    expected = corrupt.clone()
    expected[:, 1] += (f_r[:, 1, 2] - f_k[:, 1, 2])[:, None] * sae.W_dec[2]
    assert t.allclose(out, expected, atol=1e-5), "one kept feature changes only its own position and direction"
    keep_err = t.zeros(3, dtype=t.bool)
    keep_err[0] = True
    out = fn(sae, resid, nothing, keep_err, f_k, e_k)
    expected = corrupt.clone()
    expected[:, 0] += e_r[:, 0] - e_k[:, 0]
    assert t.allclose(out, expected, atol=1e-5), "a kept error node carries the run's own error"
    print("All tests in test_restrict_to_graph passed!")


def test_random_graph_like(fn):
    masks = [t.zeros(2, 5, dtype=t.bool), t.zeros(2, 5, dtype=t.bool)]
    masks[0][0, :3] = True
    masks[1][1, 4] = True
    pool = [t.ones(2, 5, dtype=t.bool), t.ones(2, 5, dtype=t.bool)]
    pool[1][0] = False
    generator = t.Generator().manual_seed(0)
    seen = set()
    layer_counts = set()
    for _ in range(30):
        random_masks = fn(masks, pool, generator)
        assert len(random_masks) == len(pool)
        assert all(m.shape == p.shape and m.dtype == t.bool for m, p in zip(random_masks, pool))
        assert sum(int(m.sum()) for m in random_masks) == 4, "same number of nodes as the graph"
        assert all(not (m & ~p).any() for m, p in zip(random_masks, pool)), "draw only from the pool"
        seen.add(tuple(t.cat([m.flatten() for m in random_masks]).tolist()))
        layer_counts.add(int(random_masks[1].sum()))
    assert len(seen) > 5, "different draws should differ"
    assert len(layer_counts) > 1, "sample globally so that the number drawn from each layer can vary"
    first, second = [fn(masks, pool, t.Generator().manual_seed(7)) for _ in range(2)]
    assert all(t.equal(a, b) for a, b in zip(first, second)), "replay the same draw with the supplied generator"
    pool[0].zero_()
    redistributed = fn(masks, pool, generator)
    assert [int(m.sum()) for m in redistributed] == [0, 4], "sample across the whole pool, not layer by layer"
    print("All tests in test_random_graph_like passed!")


def test_compare_graphs(fn):
    selected = [t.tensor([[True, False, False, False]])]
    pool = [~selected[0]]
    all_err = t.ones(1, 1, dtype=t.bool)

    def faithfulness(masks, error_mask):
        assert len(masks) == 1 and masks[0].sum() == 1, "match the number of selected features"
        # A distinct score per feature plus an offset for keeping the error node.
        score = (masks[0] * t.arange(1, 5)).sum().item()
        return (score + 4 * int(error_mask.item())) / 8

    runner = SimpleNamespace(faithfulness=faithfulness)
    generator = t.Generator().manual_seed(7)
    initial = generator.get_state()
    alone, with_errors, random = fn(runner, selected, pool, all_err, generator, 16)
    assert not t.equal(generator.get_state(), initial), "advance the supplied generator when drawing control graphs"
    assert (alone, with_errors) == (1 / 8, 5 / 8), "compare the same graph with no errors and all errors"
    assert len(random) == 16 and all(score in (6 / 8, 7 / 8, 1) for score in random), (
        "keep errors free for every random graph and return one score per draw"
    )
    assert len(set(float(score) for score in random)) > 1, "draw a new graph each time"
    after_draws = generator.get_state()
    fn(runner, selected, pool, all_err, generator, 16)
    assert not t.equal(generator.get_state(), after_draws), "continue the random sequence across calls without reseeding"
    _, _, replay = fn(runner, selected, pool, all_err, t.Generator().manual_seed(7), 16)
    assert list(replay) == list(random), "a fresh generator with the same seed should reproduce the controls"
    print("All tests in test_compare_graphs passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3
# ---------------------------------------------------------------------------------------------------------------------


def test_train_probe(fn):
    generator = t.Generator().manual_seed(0)
    x = t.randn(400, 8, generator=generator)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0.3).long()
    w, b = fn(x, y)
    assert w.shape == (8,)
    accuracy = (((x @ w + b) > 0).long() == y).float().mean()
    assert accuracy > 0.95, f"the probe should fit a linearly separable task, got {accuracy:.2f}"
    assert abs(w[0]) > abs(w[5]) * 3, "the weight should sit on the informative coordinates"
    # Raw units: a large offset must not break the bias.
    w2, b2 = fn(50.0 + 10.0 * x, y)
    assert (((50.0 + 10.0 * x) @ w2 + b2 > 0).long() == y).float().mean() > 0.9, (
        "standardise inside, return raw-unit weights"
    )
    # The first Adam update from zero has magnitude 0.05 in the standardised coordinate.
    x_small = t.tensor([[2.0, 1.0], [6.0, 1.0]])
    w, b = fn(x_small, t.tensor([0, 1]), steps=1)
    assert t.allclose(x_small @ w + b, t.tensor([-0.05, 0.05]) / 2**0.5, atol=1e-6), (
        "use the requested number of steps, sample standard deviation and a safe scale for constant columns"
    )
    # With one label flip in eight at each input, the optimum is finite. At the optimum the gradient of
    # mean BCE with respect to the standardised weight cancels the gradient of the penalty.
    x_pair = t.tensor([[-2.0, 1.0], [2.0, 1.0]]).repeat(8, 1)
    y_pair = t.tensor([0, 1] * 7 + [1, 0])
    w, b = fn(x_pair, y_pair)
    scale = x_pair.std(0) + 1e-6
    z = (x_pair - x_pair.mean(0)) / scale
    residual = (x_pair @ w + b).sigmoid() - y_pair
    gradient = z.T @ residual / len(z) + 2e-3 * (w * scale)
    assert gradient.abs().max() < 2e-4, "use mean BCE plus 1e-3 times the sum of squared standardised weights"
    print("All tests in test_train_probe passed!")


def test_probe_feature_attribution(fn):
    W_dec = t.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    w = t.tensor([2.0, -1.0])
    features = t.tensor([[1.0, 1.0, 0.5], [3.0, 1.0, 0.5], [0.0, 3.0, 0.5], [0.0, 1.0, 0.5]])
    labels = t.tensor([1, 1, 0, 0])
    scores = fn(w, W_dec, features, labels)
    assert scores.shape == (3,)
    # score_i = (w . W_dec_i) * (mean of feature i on class 1 - mean on class 0)
    expected = t.tensor([2.0 * (2.0 - 0.0), -1.0 * (1.0 - 2.0), 1.0 * 0.0])
    assert t.allclose(scores, expected, atol=1e-6), f"expected {expected.tolist()}, got {scores.tolist()}"
    assert t.allclose(fn(w, W_dec, features, 1 - labels), -expected), "preserve signed contrasts before ranking"
    repeated = [0, 1, 2, 3, 0, 1]
    assert t.allclose(fn(w, W_dec, features[repeated], labels[repeated]), expected, atol=1e-6), (
        "duplicating all examples of one class leaves the two class means unchanged"
    )
    print("All tests in test_probe_feature_attribution passed!")


def test_ablate_and_retrain(fn):
    generator = t.Generator().manual_seed(0)
    n = 600
    gender = (t.rand(n, generator=generator) > 0.5).long()
    label = (t.rand(n, generator=generator) > 0.5).long()
    # Training data is biased: label agrees with gender 95% of the time. Feature 0 = label signal, 1 = gender.
    flip = t.rand(n, generator=generator) > 0.95
    biased_label = t.where(flip, 1 - gender, gender)
    W_dec = t.eye(3)
    noise = t.randn(n, generator=generator) * 0.3
    features = t.stack([biased_label.float() + noise, gender.float() * 3.0, t.randn(n, generator=generator) * 0.1], 1)
    train = slice(0, 400)
    test = slice(400, n)
    # In the test split the label is independent of gender.
    test_label = label[test]
    features_test = features[test].clone()
    features_test[:, 0] = test_label.float() + noise[test]
    result = fn(
        features[train] @ W_dec, biased_label[train], features[train], W_dec, [1],
        features_test @ W_dec, test_label, features_test, gender[test],
    )  # fmt: skip
    keys = {"accuracy", "worst_group_accuracy", "groups"}
    assert keys <= set(result), f"return a dict with {keys}"
    base = fn(
        features[train] @ W_dec, biased_label[train], features[train], W_dec, [],
        features_test @ W_dec, test_label, features_test, gender[test],
    )  # fmt: skip
    assert result["worst_group_accuracy"] > base["worst_group_accuracy"] + 0.1, (
        "removing the gender feature should help"
    )
    assert result["worst_group_accuracy"] > 0.8
    # The non-feature residual alone separates the training examples. Removing both listed decoder rows leaves
    # test-group accuracies 1/1, 1/2, 0/1 and 2/3. The four groups have different sizes.
    W_dec = t.tensor([[-3.0], [1.0], [2.0]])
    train_y = t.tensor([0, 1, 0, 1])
    train_f = t.tensor([[0.0, 0.0, 6.0], [4.0, 0.0, 0.0]]).repeat(2, 1)
    train_x = (2 * train_y - 1)[:, None] + train_f @ W_dec
    test_y = t.tensor([0, 0, 0, 1, 1, 1, 1])
    test_g = t.tensor([0, 1, 1, 0, 1, 1, 1])
    test_f = t.tensor([[4.0, 0.0, 0.0]]).repeat(7, 1)
    test_x = t.tensor([[-1.0], [-1.0], [1.0], [-1.0], [1.0], [1.0], [-1.0]]) + test_f @ W_dec
    original = train_x.clone(), test_x.clone()
    result = fn(train_x, train_y, train_f, W_dec, [0, 2], test_x, test_y, test_f, test_g)
    assert t.equal(train_x, original[0]) and t.equal(test_x, original[1]), "keep inputs unchanged for later comparisons"
    assert t.allclose(t.as_tensor(result["groups"], dtype=t.float32), t.tensor([1.0, 0.5, 0.0, 2 / 3])), (
        "retrain and evaluate after subtracting the chosen decoder contributions, then order groups by (label, gender)"
    )
    assert abs(result["accuracy"] - 4 / 7) < 1e-6, "weight every example equally in overall accuracy"
    assert result["worst_group_accuracy"] == 0, "report the minimum over the four groups"
    # Identical zero inputs and balanced labels leave the zero-initialised probe at a zero logit.
    zero = t.zeros(4, 1)
    y, g = t.tensor([0, 0, 1, 1]), t.tensor([0, 1, 0, 1])
    tied = fn(zero, y, zero, t.ones(1, 1), [], zero, y, zero, g)
    assert list(tied["groups"]) == [1, 1, 0, 0], "predict class 0 for an exact tie at logit 0"
    print("All tests in test_ablate_and_retrain passed!")
