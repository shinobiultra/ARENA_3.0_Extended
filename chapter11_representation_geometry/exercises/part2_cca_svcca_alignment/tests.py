"""Tests for [11.2] CCA, SVCCA and Representation Alignment.

Every test takes the learner's own function(s). Oracles are known correlations, library identities and hand-worked rows,
so no test needs a model download."""
from typing import Callable

import torch as t


def known_paired_views():
    """Two views whose three canonical correlations (0.95, 0.60, 0.10) are known exactly."""
    gen = t.Generator().manual_seed(802)
    raw = t.randn(96, 6, generator=gen, dtype=t.float64)
    raw = raw - raw.mean(0)
    q = t.linalg.qr(raw, mode="reduced").Q * (len(raw) - 1) ** 0.5
    rho = t.tensor([0.95, 0.6, 0.1], dtype=t.float64)
    a = t.tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 2.0]], dtype=t.float64)
    b = t.tensor([[1.0, 0.0, 2.0], [1.0, 2.0, 0.0], [0.0, 1.0, 3.0]], dtype=t.float64)
    x = q[:, :3] @ a + 7
    y = (q[:, :3] * rho + q[:, 3:] * t.sqrt(1 - rho.square())) @ b - 13
    return x, y, rho


def raises(error, call):
    """True if `call()` raises `error`, whatever its message says (no pytest needed in the learner's environment)."""
    try:
        call()
    except error:
        return True
    return False


def test_whitening_covariance_rank_and_training_only_fit(svd_whitener: Callable):
    gen = t.Generator().manual_seed(801)
    x = t.randn(80, 4, generator=gen, dtype=t.float64)
    x[:, 3] = x[:, 0] + x[:, 1]
    fitted = svd_whitener(x)
    q = (x - fitted["mean"]) @ fitted["whitening"]
    assert fitted["retained_rank"] == 3, "A duplicated linear direction must not create another canonical coordinate."
    t.testing.assert_close(q.T @ q / (len(x) - 1), t.eye(3, dtype=x.dtype), atol=1e-10, rtol=1e-10, msg="Whitened training rows must have identity covariance.")
    original = fitted["mean"].clone()
    _ = (x + 100 - fitted["mean"]) @ fitted["whitening"]
    t.testing.assert_close(fitted["mean"], original, rtol=0, atol=0)
    assert raises(ValueError, lambda: svd_whitener(t.ones(8, 3))), "A constant view has no canonical coordinate: raise a ValueError."
    print("All tests in `test_whitening_covariance_rank_and_training_only_fit` passed!")


def test_svcca_variance_cutoff_can_remove_a_low_variance_feature(svd_whitener: Callable):
    x, _, _ = known_paired_views()
    x = x - x.mean(0)
    orth = t.linalg.qr(x, mode="reduced").Q
    scaled = orth * t.tensor([10.0, 2.0, 0.01], dtype=x.dtype)
    fitted = svd_whitener(scaled, variance_fraction=0.99)
    assert fitted["retained_rank"] == 2, "The 99% variance cutoff should remove the tiny third direction."
    t.testing.assert_close(fitted["basis"].T @ t.tensor([0.0, 0.0, 1.0], dtype=x.dtype), t.zeros(2, dtype=x.dtype), atol=1e-10, rtol=0)
    assert svd_whitener(scaled, variance_fraction=0.9)["retained_rank"] == 1, "Variance is the squared singular value: 10 and 2 hold 96% and 4%."
    assert svd_whitener(scaled, max_rank=1)["retained_rank"] == 1, "An explicit rank cap must apply after variance selection."
    print("All tests in `test_svcca_variance_cutoff_can_remove_a_low_variance_feature` passed!")


def test_canonical_correlations_match_known_oracle_under_affine_maps(fit_cca: Callable, heldout_correlations: Callable):
    x, y, rho = known_paired_views()
    fit = fit_cca(x, y)
    t.testing.assert_close(fit["correlations"], rho, atol=1e-10, rtol=1e-10, msg="The canonical correlations must be 0.95, 0.60 and 0.10.")
    t.testing.assert_close(heldout_correlations(x, y, fit), rho, atol=1e-10, rtol=1e-10)
    left = (x - fit["left"]["mean"]) @ fit["x_map"]
    right = (y - fit["right"]["mean"]) @ fit["y_map"]
    t.testing.assert_close(left.T @ right / (len(x) - 1), t.diag(rho), atol=1e-10, rtol=1e-10, msg="Canonical coordinates are uncorrelated except pair by pair.")
    t.testing.assert_close(left.T @ left / (len(x) - 1), t.eye(3, dtype=x.dtype), atol=1e-10, rtol=1e-10, msg="Each view's canonical coordinates have unit variance.")
    spread = (x - x.mean(0)) @ t.linalg.inv(t.linalg.cholesky(t.cov(x.T)).T) * t.tensor([10.0, 2.0, 0.01], dtype=x.dtype)
    assert len(fit_cca(spread, y, variance_fraction=0.99)["correlations"]) == 2, "Pass variance_fraction on to your svd_whitener: with a 99% cut the first view here keeps two of its three directions."
    assert len(fit_cca(x, y, max_rank=1)["correlations"]) == 1, "Pass max_rank on to your svd_whitener, for both views."
    print("All tests in `test_canonical_correlations_match_known_oracle_under_affine_maps` passed!")


def test_heldout_direction_is_fixed_and_negative_correlation_is_visible(fit_cca: Callable, heldout_correlations: Callable, paired_column_correlations: Callable):
    x, y, _ = known_paired_views()
    fit = fit_cca(x, y)
    inverted = 2 * fit["right"]["mean"] - y
    t.testing.assert_close(heldout_correlations(x, inverted, fit), -fit["correlations"], atol=1e-10, rtol=1e-10, msg="Reversing the target must reverse the sign: do not take absolute values.")
    undefined = paired_column_correlations(t.ones(8, 2), t.ones(8, 2))
    assert t.isnan(undefined).all(), "Constant coordinates have undefined correlation (NaN), not a perfect match."
    print("All tests in `test_heldout_direction_is_fixed_and_negative_correlation_is_visible` passed!")


def test_independent_high_width_views_overfit_training_and_fail_heldout(fit_cca: Callable, heldout_correlations: Callable):
    gen = t.Generator().manual_seed(803)
    x = t.randn(24, 40, generator=gen, dtype=t.float64)
    y = t.randn(24, 45, generator=gen, dtype=t.float64)
    fit = fit_cca(x, y, components=10)
    t.testing.assert_close(fit["correlations"], t.ones(10, dtype=x.dtype), atol=1e-10, rtol=1e-10, msg="Wide independent views must reach correlation 1 on their training rows.")
    test_x = t.randn(1000, 40, generator=gen, dtype=t.float64)
    test_y = t.randn(1000, 45, generator=gen, dtype=t.float64)
    assert heldout_correlations(test_x, test_y, fit).abs().max() < 0.12, "On new rows the same fixed maps must expose the illusion."
    print("All tests in `test_independent_high_width_views_overfit_training_and_fail_heldout` passed!")


def test_procrustes_preserves_lengths_and_cannot_undo_anisotropic_scaling(fit_procrustes: Callable):
    gen = t.Generator().manual_seed(804)
    x = t.randn(80, 3, generator=gen, dtype=t.float64)
    rotation = t.linalg.qr(t.randn(3, 3, generator=gen, dtype=t.float64)).Q
    y = x @ rotation + 11
    fit = fit_procrustes(x, y)
    predicted = (x - fit["mean_x"]) @ fit["rotation"] + fit["mean_y"]
    t.testing.assert_close(predicted, y, atol=1e-10, rtol=1e-10, msg="A rotated, translated copy must be recovered exactly.")
    t.testing.assert_close(fit["rotation"].T @ fit["rotation"], t.eye(3, dtype=x.dtype), atol=1e-10, rtol=1e-10, msg="The map must be orthogonal.")
    stretched = x * t.tensor([1.0, 3.0, 8.0], dtype=x.dtype)
    wrong = fit_procrustes(x, stretched)
    error = ((x - wrong["mean_x"]) @ wrong["rotation"] + wrong["mean_y"] - stretched).square().mean()
    assert error > 1, "An orthogonal alignment cannot silently rescale one axis."
    print("All tests in `test_procrustes_preserves_lengths_and_cannot_undo_anisotropic_scaling` passed!")


def test_canonical_transport_equals_exact_linear_map_and_zero_rank_noop(fit_cca: Callable, cca_difference_transport: Callable):
    gen = t.Generator().manual_seed(805)
    x = t.randn(100, 3, generator=gen, dtype=t.float64)
    mapping = t.tensor([[2.0, 0.0, 1.0, 0.0], [0.0, 3.0, 0.0, 0.0], [1.0, 0.0, 2.0, 0.0]], dtype=x.dtype)
    y = x @ mapping + t.tensor([1.0, -2.0, 3.0, 19.0], dtype=x.dtype)
    fit = fit_cca(x, y)
    delta = t.randn(8, 3, generator=gen, dtype=x.dtype)
    transported = cca_difference_transport(delta, fit)
    t.testing.assert_close(transported, delta @ mapping, atol=1e-10, rtol=1e-10, msg="On an exact linear pair the transported difference is the true target difference.")
    t.testing.assert_close(transported[:, -1], t.zeros(8, dtype=x.dtype), atol=1e-10, rtol=0, msg="A target coordinate fixed at 19 must not move.")
    t.testing.assert_close(cca_difference_transport(delta, fit, 0), t.zeros(8, 4, dtype=x.dtype), rtol=0, atol=0, msg="Rank 0 must be an exact no-op.")
    # With every pair kept, canonical regression is ordinary least squares: an independent oracle for the correlation weights.
    noisy_x, noisy_y, _ = known_paired_views()
    noisy_fit = fit_cca(noisy_x, noisy_y)
    ols = t.linalg.lstsq(noisy_x - noisy_x.mean(0), noisy_y - noisy_y.mean(0), driver="gelsd").solution
    probe = t.randn(5, 3, generator=gen, dtype=x.dtype)
    t.testing.assert_close(cca_difference_transport(probe, noisy_fit), probe @ ols, atol=1e-8, rtol=1e-8, msg="Weight each canonical pair by its correlation: the full-rank map equals least squares.")
    one = cca_difference_transport(delta, fit, 1)
    assert not t.allclose(one, transported) and one.abs().sum() > 0, "Rank 1 keeps only the strongest canonical pair."
    print("All tests in `test_canonical_transport_equals_exact_linear_map_and_zero_rank_noop` passed!")


def test_ridge_transport_matches_primal_oracle_and_unpenalized_intercept(fit_ridge_transport: Callable):
    x, y, _ = known_paired_views()
    ridge = 0.2
    fit = fit_ridge_transport(x, y, ridge)
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    expected = t.linalg.solve(xc.T @ xc + ridge * t.eye(x.shape[1], dtype=x.dtype), xc.T @ yc)
    t.testing.assert_close(fit["weights"], expected, rtol=1e-10, atol=1e-10, msg="The dual solve must agree with the primal normal equations.")
    t.testing.assert_close(fit["mean_y"], y.mean(0), rtol=0, atol=0)
    exact = fit_ridge_transport(x, y, 0.0)
    t.testing.assert_close(exact["weights"], t.linalg.lstsq(xc, yc, driver="gelsd").solution, rtol=1e-8, atol=1e-8)
    print("All tests in `test_ridge_transport_matches_primal_oracle_and_unpenalized_intercept` passed!")


def test_distribution_kl_uses_full_vocabulary_and_correct_orientation(distribution_kl: Callable):
    p = t.tensor([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]], dtype=t.float64)
    q = t.tensor([[0.5, 0.2, 0.3], [0.2, 0.2, 0.6]], dtype=t.float64)
    expected = (p * t.log(p / q)).sum(-1)
    t.testing.assert_close(distribution_kl(p.log(), q.log()), expected, rtol=1e-12, atol=1e-12, msg="KL(target || actual) over every token.")
    t.testing.assert_close(distribution_kl(p.log(), p.log()), t.zeros(2, dtype=p.dtype), rtol=0, atol=0)
    assert not t.allclose(distribution_kl(q.log(), p.log()), expected), "KL is directional: the first argument is the donor."
    shifted = distribution_kl(p.log() + 50.0, q.log())
    t.testing.assert_close(shifted, expected, rtol=1e-9, atol=1e-9, msg="Logits are only defined up to a constant: use log_softmax.")
    print("All tests in `test_distribution_kl_uses_full_vocabulary_and_correct_orientation` passed!")


class _ResidualBlock(t.nn.Module):
    def __init__(self, width: int, gen: t.Generator):
        super().__init__()
        self.linear = t.nn.Linear(width, width)
        self.linear.weight.data = t.randn(width, width, generator=gen) * 0.5
        self.linear.bias.data = t.randn(width, generator=gen)

    def forward(self, x):
        return x + self.linear(x)


class _FakeLanguageModel(t.nn.Module):
    """Two residual blocks that act on each position separately, so an edit at one position cannot leak to another."""

    def __init__(self, width: int = 3):
        super().__init__()
        gen = t.Generator().manual_seed(21)
        self.blocks = t.nn.ModuleList(_ResidualBlock(width, gen) for _ in range(2))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def test_transport_hook_adds_the_mapped_difference_at_the_last_position(transport_hook: Callable):
    model = _FakeLanguageModel()
    gen = t.Generator().manual_seed(22)
    x = t.randn(5, 4, 3, generator=gen)  # [batch, position, width]
    mapping = t.randn(3, 3, generator=gen)  # not symmetric: transposing it must be noticed
    delta = t.randn(5, 3, generator=gen)
    clean_input = {}

    def capture_clean(module, args):  # registered first, so it sees the input before any edit
        clean_input["value"] = args[0]

    baseline = model(x)
    capture = model.blocks[1].register_forward_pre_hook(capture_clean)
    handle = model.blocks[1].register_forward_pre_hook(transport_hook(mapping, delta))
    try:
        edited = model(x)
    finally:
        handle.remove()
        capture.remove()
    before = model.blocks[0](x)  # what enters block 1
    t.testing.assert_close(clean_input["value"], before, msg="The hook must not edit the layer's input tensor in place: clone it first.")
    want = before.clone()
    want[:, -1] += delta @ mapping
    t.testing.assert_close(edited, model.blocks[1](want), msg="The last position must become its own state plus the transported difference.")
    t.testing.assert_close(edited[:, :-1], baseline[:, :-1], msg="Earlier positions must keep the recipient's own activations.")
    assert not t.allclose(edited[:, -1], baseline[:, -1]), "The last position should have changed."
    out = transport_hook(mapping.double(), delta.double())(model.blocks[1], (before, "the attention mask"))
    assert isinstance(out, tuple) and len(out) == 2 and out[1] == "the attention mask", "Return a tuple with your changed input AND all the other arguments: in GPT-2 the attention mask is one of them."
    assert out[0].dtype == before.dtype, f"The block's input is {before.dtype}, so your changed input must be too, even when the difference is float64."
    zero = model.blocks[1].register_forward_pre_hook(transport_hook(mapping, t.zeros_like(delta)))
    try:
        t.testing.assert_close(model(x), baseline, rtol=0, atol=0, msg="A zero difference must be an exact no-op.")
    finally:
        zero.remove()
    t.testing.assert_close(model(x), baseline, rtol=0, atol=0, msg="Remove the hook when you are done: the model must be unchanged after the run.")
    print("All tests in `test_transport_hook_adds_the_mapped_difference_at_the_last_position` passed!")


def test_name_change_rate_uses_the_whole_vocabulary(name_change_rate: Callable):
    # Vocabulary of six tokens. Rows: (0) the donor's name wins, (1) the original name wins,
    # (2) the donor's name beats the original but a third token wins overall, (3) the donor's name wins narrowly.
    logits = t.tensor(
        [
            [0.0, 5.0, 1.0, 0.0, 0.0, 0.0],
            [4.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 1.0, 7.0, 0.0, 0.0],
            [1.0, 3.0, 2.99, 0.0, 0.0, 0.0],
        ]
    )
    name_ids = t.tensor([1, 1, 1, 1])
    rate = name_change_rate(logits, name_ids)
    assert isinstance(rate, float), "Return a Python float."
    assert abs(rate - 0.5) < 1e-9, f"Rows 0 and 3 win with the donor's name, so the rate is 0.5; got {rate}."
    assert abs(name_change_rate(logits, t.tensor([0, 0, 2, 2])) - 0.25) < 1e-9, "Each row has its own name id; row 1 is the only one won by its name."
    assert name_change_rate(logits[:1], name_ids[:1]) == 1.0
    assert raises(ValueError, lambda: name_change_rate(logits, name_ids[:3])), "Raise a ValueError unless there is exactly one name id per row."
    print("All tests in `test_name_change_rate_uses_the_whole_vocabulary` passed!")


def test_name_score_is_other_minus_original(name_score: Callable):
    logits = t.tensor([[0.0, 5.0, 1.0], [4.0, 1.0, 9.0], [2.0, 2.0, 7.0]])
    got = name_score(logits, t.tensor([1, 0, 1]), t.tensor([0, 1, 0]))
    assert got.shape == (3,), f"Return one number per row, not {tuple(got.shape)}."
    t.testing.assert_close(got, t.tensor([5.0, 3.0, 0.0]), msg="The logit of the other name minus the logit of the original name, row by row.")
    t.testing.assert_close(name_score(logits + 7, t.tensor([1, 0, 1]), t.tensor([0, 1, 0])), got, msg="A constant added to all logits must not matter.")
    print("All tests in `test_name_score_is_other_minus_original` passed!")


def test_compare_carriers_uses_the_right_layer_direction_and_length(compare_carriers: Callable):
    """A small network of four blocks, one of them mixing positions. Every edit your hooks make is recorded and checked by hand."""
    gen = t.Generator().manual_seed(23)
    batch, positions, width = 6, 4, 5
    weights = [0.4 * t.randn(width, width, generator=gen, dtype=t.float64) for _ in range(4)]
    read_out = t.randn(width, 7, generator=gen, dtype=t.float64)
    first_states = t.randn(batch, positions, width, generator=gen, dtype=t.float64)
    runs = []

    def run(layer, make_hook):
        x = first_states
        for i in range(4):
            if i == layer:  # two batches of three sentences, as utils.run_with_hook does it
                changed = t.cat([make_hook(a, a + 3)(None, (x[a : a + 3],))[0] for a in (0, 3)])
                edit, x = changed - x, changed
            x = x + (x.cumsum(1) if i == 2 else x).matmul(weights[i]).tanh()
        logits = x[:, -1] @ read_out
        runs.append({"layer": layer, "edit": edit, "logits": logits})
        return logits

    states, x = [], first_states
    for i in range(4):
        states.append(x[:, -1])
        x = x + (x.cumsum(1) if i == 2 else x).matmul(weights[i]).tanh()
    states = t.stack(states, 1)  # [sentence, layer, width]
    donors = t.tensor([1, 0, 3, 2, 5, 4])
    mapping = 3 * t.randn(width, width, generator=gen, dtype=t.float64)
    source, target = 1, 3
    got = compare_carriers(run, states, donors, mapping, source, target, t.Generator().manual_seed(5))
    assert set(got) == {"own layers", "map", "random"}, f"Return the keys 'own layers', 'map' and 'random', not {sorted(got)}."
    made = {}
    for name, logits in got.items():
        match = [r for r in runs if t.allclose(r["logits"], logits)]
        assert match, f"'{name}' must be the logits that `run` returned."
        made[name] = match[0]
        assert match[0]["edit"][:, :-1].abs().max() == 0, f"'{name}' must leave the earlier positions alone."
    difference = states[donors, source] - states[:, source]
    carried = difference @ mapping
    layers = {name: r["layer"] for name, r in made.items()}
    assert layers == {"own layers": source, "map": target, "random": target}, f"'own layers' is added at the source layer, the other two at the target layer. Yours: {layers}."
    t.testing.assert_close(made["own layers"]["edit"][:, -1], difference, atol=1e-8, rtol=1e-8, msg="'own layers': add the donor's state minus the sentence's own state, as it is.")
    t.testing.assert_close(made["map"]["edit"][:, -1], carried, atol=1e-8, rtol=1e-8, msg="'map': add the difference after it went through the mapping.")
    noise = made["random"]["edit"][:, -1]
    t.testing.assert_close(noise.norm(dim=-1), carried.norm(dim=-1), atol=1e-4, rtol=1e-4, msg="'random': each sentence's random edit must be as long as that sentence's own mapped edit.")
    directions = noise / noise.norm(dim=-1, keepdim=True)
    draws = []
    for seed in range(40):  # one draw in five dimensions can point anywhere, so look at the average over many
        random_logits = compare_carriers(run, states, donors, mapping, source, target, t.Generator().manual_seed(100 + seed))["random"]
        edit = next(r["edit"][:, -1] for r in reversed(runs) if t.equal(r["logits"], random_logits))
        draws.append(edit / edit.norm(dim=-1, keepdim=True))
    draws = t.stack(draws)
    along = (draws * carried / carried.norm(dim=-1, keepdim=True)).sum(-1).mean()
    assert abs(float(along)) < 0.2, f"'random' must have nothing to do with the mapped edit. Over 40 draws, its mean cosine with that edit is {float(along):.2f}."
    assert draws.mean((0, 1)).norm() < 0.3, "'random' must favour no direction: draw from a normal distribution (t.randn), which has both signs."
    assert t.linalg.matrix_rank(directions) == width, "Draw a new random direction for every sentence."
    again = compare_carriers(run, states, donors, mapping, source, target, t.Generator().manual_seed(6))["random"]
    assert not t.allclose(again, got["random"]), "'random' must be drawn from the generator you were given."
    print("All tests in `test_compare_carriers_uses_the_right_layer_direction_and_length` passed!")


def test_name_table_marks_both_names_and_ignores_strangers(name_table: Callable):
    names = ["Ann", "Bob", "Cy"]
    rows = [{"original": "Ann", "other": "Cy"}, {"original": "Cy", "other": "Ann"}, {"original": "Bob", "other": "Zoe"}, {"original": "Zoe", "other": "Yan"}]
    got = name_table(rows, names)
    assert got.dtype == t.float64, "Use float64, like the states: your ridge needs matching types."
    want = t.tensor([[1, 0, 0, 0, 0, 1], [0, 0, 1, 1, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=t.float64)
    assert got.shape == want.shape, f"The table must be [sentences, 2 * names] = {tuple(want.shape)}, not {tuple(got.shape)}."
    t.testing.assert_close(got, want, msg="First the original name's column, then the other name's. A name that isn't in the list gets no 1.")
    print("All tests in `test_name_table_marks_both_names_and_ignores_strangers` passed!")


def test_wasserstein_procrustes_recovers_a_hidden_rotation_and_pairing(match_rows: Callable, wasserstein_procrustes: Callable, retrieval_accuracy: Callable):
    gen = t.Generator().manual_seed(31)
    x = t.randn(40, 4, generator=gen, dtype=t.float64)
    rotation = t.linalg.qr(t.randn(4, 4, generator=gen, dtype=t.float64)).Q
    order = t.randperm(40, generator=gen)
    y = (x @ rotation)[order]  # row j of y is row order[j] of x, rotated: the pairing is hidden
    # One matching step: with the right rotation the optimal matching is the hidden pairing.
    matched = match_rows(x @ rotation, y)
    assert t.equal(matched, t.argsort(order)), "match_rows(a, b)[i] must be the row of b nearest to a[i] in a one-to-one matching."
    # Two rows that both prefer the same partner: a one-to-one matching must split them (nearest neighbour would not).
    crowded = match_rows(t.tensor([[0.0], [0.1]], dtype=t.float64), t.tensor([[0.0], [5.0]], dtype=t.float64))
    assert sorted(crowded.tolist()) == [0, 1], "A matching is a permutation: no row of b may be used twice."
    # Started from a rotation near the hidden one, the alternation finds the hidden map.
    start = rotation @ t.linalg.matrix_exp(0.05 * (lambda m: m - m.T)(t.randn(4, 4, generator=gen, dtype=t.float64)))
    found = wasserstein_procrustes(x, y, start, steps=20)
    t.testing.assert_close(found, rotation, atol=1e-8, rtol=1e-8, msg="Alternate matching and Procrustes until the map stops changing.")
    assert retrieval_accuracy(x, y, found, t.argsort(order)) == 1.0
    assert retrieval_accuracy(x, y, t.eye(4, dtype=t.float64), t.argsort(order)) < 0.5, "An unaligned map should not retrieve the pairs."
    print("All tests in `test_wasserstein_procrustes_recovers_a_hidden_rotation_and_pairing` passed!")
