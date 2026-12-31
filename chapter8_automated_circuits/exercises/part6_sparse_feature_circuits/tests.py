"""Tests for 8.6. Each test takes the learner's function and checks it on small cases with known answers."""

from types import SimpleNamespace

import torch as t

# ---------------------------------------------------------------------------------------------------------------------
# Toy stand-ins: a small SAE and a small "rest of the model"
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


def _fake_model(seq=4, d_model=4, layers=3, seed=5):
    """A `metric_from(resid, layer)` for tests: another nonlinear function of all positions for every layer."""
    weights = t.randn(layers, seq, d_model, generator=t.Generator().manual_seed(seed))

    def metric_from(resid, layer):
        assert resid.shape[1:] == (seq, d_model), f"pass the whole residual stream (batch, seq, d_model), got {tuple(resid.shape)}"
        return t.tanh((resid * weights[layer]).sum((1, 2)) * 0.4) + 0.2 * (resid * weights[layer]).sum((1, 2))

    return metric_from


def _share(patched, plural, singular):
    return ((patched.mean() - singular.mean()) / (plural.mean() - singular.mean())).item()


def _close(a, b, tol=1e-4):
    return abs(float(a) - float(b)) < tol


# ---------------------------------------------------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------------------------------------------------


def test_rescue_map(fn):
    metric_from = _fake_model()
    generator = t.Generator().manual_seed(0)
    # Layer 0 holds the two inputs. The later layers are arbitrary tensors, so a wrong layer index shows.
    plural = {layer: t.randn(5, 4, 4, generator=generator) + 1.0 for layer in range(3)}
    singular = {layer: t.randn(5, 4, 4, generator=generator) for layer in range(3)}
    before = [plural[0].clone(), {layer: x.clone() for layer, x in singular.items()}]
    out = t.as_tensor(fn(metric_from, plural, singular))
    assert out.shape == (3, 4), f"return a (layers, seq) tensor, got {tuple(out.shape)}"
    assert t.equal(plural[0], before[0]) and all(t.equal(singular[i], before[1][i]) for i in singular), (
        "copy the singular residual stream before you write into it"
    )
    m_plural, m_singular = metric_from(plural[0], 0), metric_from(singular[0], 0)
    for layer in range(3):
        for position in range(4):
            patched = t.stack(
                [plural[layer][:, p] if p == position else singular[layer][:, p] for p in range(4)], dim=1
            )
            expected = _share(metric_from(patched, layer), m_plural, m_singular)
            assert _close(out[layer, position], expected), (
                f"layer {layer}, position {position}: expected {expected:.4f}, got {float(out[layer, position]):.4f}. "
                "Only this position comes from the plural run, and the mean over prompts comes before the ratio"
            )
    print("All tests in `test_rescue_map` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------------------------------------------------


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
    print("All tests in `test_sae_nodes_with_error` passed!")


def test_single_feature_rescues(fn):
    sae, metric_from = _fake_sae(), _fake_model()
    generator = t.Generator().manual_seed(1)
    plural, singular = t.randn(5, 4, 4, generator=generator) + 0.5, t.randn(5, 4, 4, generator=generator)
    before = singular.clone()
    candidates = t.tensor([4, 0, 3])
    out = t.as_tensor(fn(metric_from, sae, plural, singular, 1, 2, candidates))
    assert out.shape == (3,), f"return one share per candidate, got shape {tuple(out.shape)}"
    assert t.equal(singular, before), "leave the singular residual stream unchanged"
    m_plural, m_singular = metric_from(plural, 1), metric_from(singular, 1)
    delta = sae.encode(plural)[:, 2] - sae.encode(singular)[:, 2]
    for i, feature in enumerate(candidates.tolist()):
        patched = singular.clone()
        for row in range(5):
            patched[row, 2] = patched[row, 2] + delta[row, feature] * sae.W_dec[feature]
        expected = _share(metric_from(patched, 1), m_plural, m_singular)
        assert _close(out[i], expected), (
            f"feature {feature}: expected {expected:.4f}, got {float(out[i]):.4f}. Use each prompt's own difference, "
            "one feature at a time, in the order of `candidates`"
        )
    print("All tests in `test_single_feature_rescues` passed!")


def test_rescue_with_controls(fn):
    sae, metric_from = _fake_sae(), _fake_model()
    generator = t.Generator().manual_seed(2)
    plural, singular = t.randn(5, 4, 4, generator=generator) + 0.5, t.randn(5, 4, 4, generator=generator)
    before = singular.clone()
    ranked, donor, layer, position, k = t.tensor([5, 1, 3, 0, 2]), t.tensor([2, 3, 4, 0, 1]), 2, 1, 2
    out = fn(
        metric_from, sae, plural, singular, layer, position, ranked, k, donor, t.Generator().manual_seed(3), draws=12
    )
    names = {"top features", "one word later", "random features", "other singular", "other plural"}
    assert names <= set(out), f"missing entries: {sorted(names - set(out))}"
    assert t.equal(singular, before), "leave the singular residual stream unchanged"
    m_plural, m_singular = metric_from(plural, layer), metric_from(singular, layer)
    f_plural, f_singular = sae.encode(plural)[:, position], sae.encode(singular)[:, position]

    def expected(values, ids, where):
        push = sum((values[:, i] - f_singular[:, i])[:, None] * sae.W_dec[i] for i in ids)
        patched = singular.clone()
        patched[:, where] = patched[:, where] + push
        return _share(metric_from(patched, layer), m_plural, m_singular)

    top = ranked[:k].tolist()
    for name, value, message in (
        ("top features", expected(f_plural, top, position), "patch all k features at once"),
        ("one word later", expected(f_plural, top, position + 1), "add the push from `position` at `position + 1`"),
        (
            "other singular",
            expected(f_singular[donor], top, position),
            "values from row donor[i] of the singular run, minus row i's own singular values",
        ),
        (
            "other plural",
            expected(f_plural[donor], top, position),
            "values from row donor[i] of the plural run, minus row i's own singular values",
        ),
    ):
        assert _close(out[name], value), f"{name!r}: expected {value:.4f}, got {float(out[name]):.4f}: {message}"
    draws = [float(value) for value in out["random features"]]
    assert len(draws) == 12, "return one share per draw, not their mean"
    pairs = [
        expected(f_plural, [a, b], position) for i, a in enumerate(ranked.tolist()) for b in ranked.tolist()[i + 1 :]
    ]
    assert all(min(abs(draw - pair) for pair in pairs) < 1e-4 for draw in draws), (
        "each random draw gives k different features from `ranked` their plural values at `position`"
    )
    assert len({round(draw, 4) for draw in draws}) > 3, "draw a new set of features each time"
    print("All tests in `test_rescue_with_controls` passed!")


def test_noun_lists(plural_no_s, singular_with_s, is_one_token):
    assert len(plural_no_s) >= 4 and len(singular_with_s) >= 4, "write at least four nouns in each list"
    for word in [*plural_no_s, *singular_with_s]:
        assert word == word.strip().lower(), f"write {word!r} in lower case, without spaces around it"
        assert is_one_token(word), f"{word!r} is more than one GPT-2 token, please choose another noun"
    wrong = [word for word in plural_no_s if word.endswith("s")]
    assert not wrong, f"these end in s, so spelling explains them too: {wrong}"
    wrong = [word for word in singular_with_s if not word.endswith("s")]
    assert not wrong, f"these don't end in s: {wrong}"
    print("All tests in `test_noun_lists` passed!")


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
    print("All tests in `test_layer_node_scores` passed!")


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
    fixed = t.randn(2, 3, 4, generator=generator)
    out = fn(sae, resid, everything, keep_err, f_k, e_k, fixed)
    expected = sae.decode(f_r) + e_k
    expected[:, 0] += fixed[:, 0] - e_k[:, 0]
    assert t.allclose(out, expected, atol=1e-5), (
        "with `fixed_error`, a kept error node takes its value from there. The other error nodes stay singular"
    )
    print("All tests in `test_restrict_to_graph` passed!")


def test_compare_graphs(fn, random_graph_like):
    selected = [t.tensor([[True, False, False, False]])]
    pool = [~selected[0]]
    all_err = t.ones(1, 1, dtype=t.bool)
    seen_fixed = []

    def faithfulness(masks, error_mask, fixed_errors=False):
        assert len(masks) == 1 and masks[0].sum() == 1, "match the number of selected features"
        seen_fixed.append(fixed_errors)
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
    assert not any(seen_fixed), "by default the error nodes are recomputed"
    after_draws = generator.get_state()
    seen_fixed.clear()
    fn(runner, selected, pool, all_err, generator, 16, fixed_errors=True)
    assert all(seen_fixed) and len(seen_fixed) == 18, "pass `fixed_errors` on in every call"
    assert not t.equal(generator.get_state(), after_draws), "continue the random sequence across calls without reseeding"
    print("All tests in `test_compare_graphs` passed!")


def test_blank_model_score(fn):
    b_U = t.tensor([0.5, 3.0, 1.0, -7.0])
    assert _close(fn(b_U, 1, 2, 4.0, -4.0), 0.75), "the blank model's metric is 3 - 1 = 2, three quarters of the way up"
    assert _close(fn(b_U, 2, 1, 4.0, -4.0), 0.25), "keep the sign: this blank model prefers the other word"
    assert _close(fn(b_U, 0, 0, 3.0, -1.0), 0.25), "equal logits give a metric of 0, which is not a score of 0"
    print("All tests in `test_blank_model_score` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4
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
    print("All tests in `test_train_probe` passed!")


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
    print("All tests in `test_probe_feature_attribution` passed!")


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
    print("All tests in `test_ablate_and_retrain` passed!")
