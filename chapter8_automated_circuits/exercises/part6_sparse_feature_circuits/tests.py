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
    print("All tests in test_exact_edge_patch_scores passed!")


def test_edge_scores_ig(fn):
    edges = t.tensor([[2.0, 0.0], [0.5, 1.0]])
    clean, corrupt = t.tensor([1.0, 1.0]), t.tensor([0.0, 1.0])
    # A linear readout: gradient is constant, so any number of steps gives the exact answer.
    linear = lambda r: (t.tensor([1.0, -1.0]) * r).sum(-1)  # noqa: E731
    for steps in (1, 5):
        out = fn(clean, corrupt, edges, linear, steps)
        assert t.allclose(out, t.tensor([[2.0, 0.0], [0.0, 0.0]]), atol=1e-6), "linear readout: score = weight * delta"
    # One step is the gradient at the clean point (EAP).
    r_clean = (clean @ edges).requires_grad_(True)
    _tanh_readout(r_clean).backward()
    eap = fn(clean, corrupt, edges, _tanh_readout, 1)
    assert abs(eap[0, 0] - 2.0 * r_clean.grad[0]) < 1e-6, "with one step, take the gradient at the clean point"
    # Many steps converge to the exact patch on this edge, whose receiver has no other changing input.
    exact = _tanh_readout(clean @ edges) - _tanh_readout(t.tensor([0.5, 1.0]))
    assert abs(fn(clean, corrupt, edges, _tanh_readout, 2000)[0, 0] - exact) < 3e-3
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
    manual = ((f_c - f_k)[:, 1, 2] * (grad[:, 1] @ sae.W_dec.T)[:, 2]).mean()
    assert abs(feature_scores[1, 2] - manual) < 1e-5
    manual_err = ((e_c - e_k)[:, 2] * grad[:, 2]).sum(-1).mean()
    assert abs(error_scores[2] - manual_err) < 1e-5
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
    print("All tests in test_skip_edge_scores passed!")


def test_threshold_feature_graph(fn):
    feature_scores = [t.tensor([[0.5, -2.0, 0.0], [0.1, 0.0, 3.0]])]
    error_scores = t.tensor([[0.2, -1.5]])
    masks, error_mask = fn(feature_scores, error_scores, 1.0)
    assert masks[0].tolist() == [[False, True, False], [False, False, True]], "keep |score| >= tau, negatives too"
    assert error_mask.tolist() == [[False, True]]
    masks, _ = fn(feature_scores, error_scores, 0.5)
    assert masks[0][0, 0], "a score equal to tau is kept"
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
    for _ in range(30):
        random_masks = fn(masks, pool, generator)
        assert sum(int(m.sum()) for m in random_masks) == 4, "same number of nodes as the graph"
        assert all(not (m & ~p).any() for m, p in zip(random_masks, pool)), "draw only from the pool"
        seen.add(tuple(m.flatten().tolist() for m in random_masks).__repr__())
    assert len(seen) > 5, "different draws should differ"
    print("All tests in test_random_graph_like passed!")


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
    keys = {"accuracy", "worst_group_accuracy"}
    assert keys <= set(result), f"return a dict with {keys}"
    base = fn(
        features[train] @ W_dec, biased_label[train], features[train], W_dec, [],
        features_test @ W_dec, test_label, features_test, gender[test],
    )  # fmt: skip
    assert result["worst_group_accuracy"] > base["worst_group_accuracy"] + 0.1, (
        "removing the gender feature should help"
    )
    assert result["worst_group_accuracy"] > 0.8
    print("All tests in test_ablate_and_retrain passed!")
