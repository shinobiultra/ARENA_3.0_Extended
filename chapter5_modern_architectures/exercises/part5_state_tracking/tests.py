"""Tests for 5.5. Each takes the learner's function; with no argument it tests the solution.

Where the answer is known independently (a scalar loop, `F.scaled_dot_product_attention`, a hand-built state), the
test checks against that, not against the solution.
"""

from collections.abc import Callable
from types import SimpleNamespace

import torch as t
import torch.nn.functional as F


def _solutions():
    from chapter5_modern_architectures.exercises.part5_state_tracking import solutions

    return solutions


def _reference_brackets(batch, seq_len, *, max_depth=3, seed=0):
    """Scalar transition enumeration using the same random-action tape as the generator."""
    rng = t.Generator().manual_seed(seed)
    depths = [0] * batch
    labels = [[] for _ in range(batch)]
    for _ in range(seq_len):
        proposals = t.randint(0, 2, (batch,), generator=rng).tolist()
        for row, proposal in enumerate(proposals):
            if depths[row] == 0:
                step = 1
            elif depths[row] == max_depth:
                step = -1
            else:
                step = 1 if proposal else -1
            depths[row] += step
            labels[row].append(depths[row])
    return SimpleNamespace(states=t.tensor(labels, dtype=t.long))


def test_generate_bracket_depth_task(generate_bracket_depth_task: Callable | None = None):
    generate_bracket_depth_task = generate_bracket_depth_task or _solutions().generate_bracket_depth_task
    batch = generate_bracket_depth_task(batch=8, seq_len=20, max_depth=3, seed=1)
    assert batch.tokens.shape == batch.states.shape == (8, 20), "tokens and states are both (batch, seq_len)"
    assert int(batch.states.min()) >= 0, "Bracket depth should never go negative."
    assert int(batch.states.max()) <= 3, "Bracket depth should respect max_depth."
    deltas = t.where(batch.tokens.bool(), 1, -1)
    t.testing.assert_close(batch.states, deltas.cumsum(dim=-1), msg="states should be the running sum of +1 (open) and -1 (close)")
    t.testing.assert_close(batch.states, _reference_brackets(8, 20, max_depth=3, seed=1).states, msg="should match the scalar reference")
    deep = generate_bracket_depth_task(batch=4, seq_len=30, max_depth=5, seed=2)
    assert int(deep.states.max()) <= 5 and int(deep.states.max()) > 3, "max_depth should be respected, whatever its value"
    t.testing.assert_close(
        generate_bracket_depth_task(batch=3, seq_len=9, seed=4).tokens,
        generate_bracket_depth_task(batch=3, seq_len=9, seed=4).tokens,
        msg="the same seed must give the same batch",
    )
    print("All tests in `test_generate_bracket_depth_task` passed!")


def test_generate_parity_task(generate_parity_task: Callable | None = None):
    generate_parity_task = generate_parity_task or _solutions().generate_parity_task
    batch = generate_parity_task(batch=6, seq_len=12, seed=3)
    assert batch.tokens.shape == batch.states.shape == (6, 12)
    assert set(batch.tokens.unique().tolist()) <= {0, 1}, "tokens are bits"
    for row in range(6):
        ones = 0
        for pos in range(12):
            ones += int(batch.tokens[row, pos])
            assert int(batch.states[row, pos]) == ones % 2, (
                f"state at position {pos} should be the parity of the 1s so far (sequence {row}): "
                f"expected {ones % 2}, got {int(batch.states[row, pos])}"
            )
    t.testing.assert_close(
        generate_parity_task(batch=3, seq_len=9, seed=4).tokens,
        generate_parity_task(batch=3, seq_len=9, seed=4).tokens,
        msg="the same seed must give the same batch",
    )
    print("All tests in `test_generate_parity_task` passed!")


def test_negative_eigenvalues(negative_eigenvalue_transition: Callable | None = None, allow_negative_eigenvalues: Callable | None = None):
    from chapter5_modern_architectures.exercises.part5_state_tracking.mamba_backbone import selective_scan_recurrent

    sol = _solutions()
    negative_eigenvalue_transition = negative_eigenvalue_transition or sol.negative_eigenvalue_transition
    allow_negative_eigenvalues = allow_negative_eigenvalues or sol.allow_negative_eigenvalues
    mapped = negative_eigenvalue_transition(t.tensor([0.0, 0.25, 0.5, 1.0]))
    t.testing.assert_close(mapped, t.tensor([-1.0, -0.5, 0.0, 1.0]), msg="the map should send 0, 0.25, 0.5, 1 to -1, -0.5, 0, 1")

    plain = sol.TinyMambaStateClassifier(num_states=2)
    layers = plain.backbone.layers
    assert all(layer.transition_map is None for layer in layers), "a fresh model has no transition map"
    model = allow_negative_eigenvalues(sol.TinyMambaStateClassifier(num_states=2))
    assert isinstance(model, sol.TinyMambaStateClassifier), "return the model"
    assert all(layer.transition_map is not None for layer in model.backbone.layers), "every layer needs the map"
    assert all(layer.transition_map is None for layer in layers), "only the model you pass in changes"

    # A hand state: a huge step size makes the usual transition ~0 (so the map gives -1), and there is no input,
    # so the state must flip sign every step and keep its size.
    steps, d_inner, d_state = 4, 4, 3
    run = selective_scan_recurrent(
        u=t.zeros(1, steps, d_inner),
        delta=t.full((1, steps, d_inner), 50.0),
        A_log=t.zeros(d_inner, d_state),
        B=t.zeros(1, steps, d_state),
        C=t.ones(1, steps, d_state),
        initial_state=t.ones(1, d_inner, d_state),
        transition_map=model.backbone.layers[0].transition_map,
    )
    expected = t.tensor([-1.0, 1.0, -1.0, 1.0]).view(1, steps, 1).expand(1, steps, d_inner) * d_state
    t.testing.assert_close(run, expected, msg=(
        "starting from a state of ones with a transition of -1, the readout should alternate -3, 3, -3, 3 "
        f"(sign flips, size kept); got {run[0, :, 0].tolist()}"
    ))
    print("All tests in `test_negative_eigenvalues` passed!")


def test_mamba_state_tracker_shapes(TinyMambaStateClassifier: type | None = None):
    TinyMambaStateClassifier = TinyMambaStateClassifier or _solutions().TinyMambaStateClassifier
    model = TinyMambaStateClassifier(num_states=4).eval()
    tokens = t.tensor([[1, 0, 1, 1, 0], [1, 1, 0, 0, 1]])
    with t.inference_mode():
        logits, hidden = model(tokens, return_hidden_states=True)
        plain = model(tokens)
    assert logits.shape == (2, 5, 4), "return one depth logit vector per token"
    assert hidden.shape[:2] == tokens.shape, "preserve batch and sequence axes"
    t.testing.assert_close(plain, logits, msg="return_hidden_states should only add the hidden states")
    # causality: changing the last token must not change earlier outputs
    changed = tokens.clone()
    changed[:, -1] = 1 - changed[:, -1]
    with t.inference_mode():
        t.testing.assert_close(model(changed)[:, :-1], logits[:, :-1], msg="a recurrent model is causal")
    print("All tests in `test_mamba_state_tracker_shapes` passed!")


def test_transformer_block(TransformerBlock: type | None = None):
    TransformerBlock = TransformerBlock or _solutions().TransformerBlock
    t.manual_seed(0)
    block = TransformerBlock(24, 2).eval()
    x = t.randn(3, 7, 24)
    out = block(x)
    assert out.shape == x.shape, f"the block keeps the shape {tuple(x.shape)}; got {tuple(out.shape)}"

    # independent oracle: the same block built from the library's causal attention
    q, k, v = (z.view(3, 7, 2, 12).transpose(1, 2) for z in block.qkv(block.norm1(x)).chunk(3, dim=-1))
    mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(3, 7, 24)
    expected = x + block.proj(mixed)
    expected = expected + block.mlp(block.norm2(expected))
    t.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5, msg=(
        "should equal pre-norm causal attention (scores / sqrt(d_head), future masked, softmax, mix values, project) "
        "plus a residual, then a pre-norm MLP plus a residual"
    ))
    later = x.clone()
    later[:, -1] += 5.0
    t.testing.assert_close(block(later)[:, :-1], out[:, :-1], atol=1e-5, rtol=1e-5, msg=(
        "changing the last position changed an earlier output: some position is reading the future (mask the upper triangle)"
    ))
    print("All tests in `test_transformer_block` passed!")


def test_tiny_transformer(TinyTransformerClassifier: type | None = None):
    sol = _solutions()
    TinyTransformerClassifier = TinyTransformerClassifier or sol.TinyTransformerClassifier
    t.manual_seed(1)
    model = TinyTransformerClassifier(num_states=3).eval()
    tokens = t.randint(0, 2, (2, 40))
    with t.no_grad():
        logits = model(tokens)
    assert logits.shape == (2, 40, 3), "one logit vector per token, also for sequences longer than any seen in training"
    # positions must be used: the same bit at two positions gets different outputs
    with t.no_grad():
        same = model(t.zeros(1, 6, dtype=t.long))[0]
    assert not t.allclose(same[0], same[3], atol=1e-4), "add the sinusoidal position codes to the embeddings"
    with t.no_grad():
        changed = tokens.clone()
        changed[:, -1] = 1 - changed[:, -1]
        t.testing.assert_close(model(changed)[:, :-1], logits[:, :-1], atol=1e-5, rtol=1e-5, msg="the model must be causal")
    mamba = sol.TinyMambaStateClassifier(num_states=3)
    sizes = [sum(p.numel() for p in m.parameters()) for m in (model, mamba)]
    assert 0.7 < sizes[0] / sizes[1] < 1.4, f"the two models should be about the same size, got {sizes}"
    print("All tests in `test_tiny_transformer` passed!")


def test_train_state_tracker(
    train_state_tracker: Callable | None = None,
    allow_negative_eigenvalues: Callable | None = None,
    TinyMambaStateClassifier: type | None = None,
    generate_parity_task: Callable | None = None,
):
    sol = _solutions()
    train_state_tracker = train_state_tracker or sol.train_state_tracker
    allow_negative_eigenvalues = allow_negative_eigenvalues or sol.allow_negative_eigenvalues
    TinyMambaStateClassifier = TinyMambaStateClassifier or sol.TinyMambaStateClassifier
    generate_parity_task = generate_parity_task or sol.generate_parity_task
    t.manual_seed(0)
    model = allow_negative_eigenvalues(TinyMambaStateClassifier(num_states=2))
    before = [p.detach().clone() for p in model.parameters()]
    trained, losses = train_state_tracker(
        model, lambda batch, seq_len, seed: generate_parity_task(batch, seq_len, seed=seed), steps=60, batch_size=32, seq_len=16, seed=3
    )
    assert len(losses) == 60, "record one loss per optimizer step"
    assert all(0 <= loss < 10 for loss in losses), "losses must be finite"
    assert any(not t.equal(a, b) for a, b in zip(before, trained.parameters())), "the optimizer should change the parameters"
    assert losses[-1] < losses[0] - 0.1, f"loss should fall on parity with negative eigenvalues; got {losses[0]:.3f} -> {losses[-1]:.3f}"
    assert not trained.training, "return the model in eval mode"
    print("All tests in `test_train_state_tracker` passed!")


def test_position_accuracy(position_accuracy: Callable | None = None):
    position_accuracy = position_accuracy or _solutions().position_accuracy

    class RightThenWrong(t.nn.Module):
        """Exactly right on the first 4 positions of a parity task, always wrong afterwards."""

        def forward(self, tokens):
            truth = tokens.cumsum(-1) % 2
            guess = t.where(t.arange(tokens.shape[1]) < 4, truth, 1 - truth)
            return F.one_hot(guess, 2).float()

    def make_batch(batch, seq_len, seed):
        tokens = t.randint(0, 2, (batch, seq_len), generator=t.Generator().manual_seed(seed))
        return SimpleNamespace(tokens=tokens, states=tokens.cumsum(-1) % 2)

    result = position_accuracy(RightThenWrong(), make_batch, 10, batch_size=64, seed=0)
    assert result.shape == (10,), f"return one accuracy per position, shape (10,); got {tuple(result.shape)}"
    t.testing.assert_close(result, t.tensor([1.0] * 4 + [0.0] * 6), msg="accuracy should be 1 on the first four positions and 0 after")
    print("All tests in `test_position_accuracy` passed!")


def test_collect_recurrent_states_matches_full_forward(collect_recurrent_states: Callable | None = None):
    sol = _solutions()
    collect_recurrent_states = collect_recurrent_states or sol.collect_recurrent_states
    t.manual_seed(3)
    model = sol.TinyMambaStateClassifier(num_states=4).eval()
    tokens = sol.generate_bracket_depth_task(batch=3, seq_len=9, max_depth=3, seed=4).tokens
    with t.inference_mode():
        full_logits = model(tokens)
        cached_logits, states = collect_recurrent_states(model, tokens)
    t.testing.assert_close(cached_logits, full_logits, atol=1e-5, rtol=1e-5)
    features = model.backbone.config.d_inner * model.backbone.config.d_state
    assert states.shape == (3, 9, features), f"expected one flattened state per token, shape (3, 9, {features}); got {tuple(states.shape)}"
    assert not t.allclose(states[:, 0], states[:, -1]), "the state should change as tokens are consumed"
    print("All tests in `test_collect_recurrent_states_matches_full_forward` passed!")


def test_state_probe_recovers_exact_control(fit_state_probe: Callable | None = None, state_probe_accuracy: Callable | None = None):
    sol = _solutions()
    fit_state_probe = fit_state_probe or sol.fit_state_probe
    state_probe_accuracy = state_probe_accuracy or sol.state_probe_accuracy
    labels = t.tensor([[0, 1, 2, 3], [3, 2, 1, 0]]).repeat(8, 1)
    exact = F.one_hot(labels, num_classes=4).float()
    probe = fit_state_probe(exact, labels, ridge=1e-3)
    accuracy = state_probe_accuracy(exact, labels, probe)
    assert accuracy == 1.0, f"the exact-state control should decode perfectly, got {accuracy:.3f}"
    mask = t.zeros_like(labels, dtype=t.bool)
    mask[:, :2] = True
    assert state_probe_accuracy(exact, labels, probe, mask) == 1.0, "the mask picks positions to score"
    assert probe.weight.shape == (4, 4) and probe.bias.shape == (4,), "weight is (features, classes) and bias is (classes,)"
    print("All tests in `test_state_probe_recovers_exact_control` passed!")


def test_shuffled_probe_is_at_chance(fit_state_probe: Callable | None = None, state_probe_accuracy: Callable | None = None):
    sol = _solutions()
    fit_state_probe = fit_state_probe or sol.fit_state_probe
    state_probe_accuracy = state_probe_accuracy or sol.state_probe_accuracy
    t.manual_seed(0)
    labels = t.randint(0, 4, (200, 6))
    features = F.one_hot(labels, num_classes=4).float() + 0.01 * t.randn(200, 6, 4)
    real = state_probe_accuracy(features, labels, fit_state_probe(features, labels))
    shuffled = state_probe_accuracy(features, labels, fit_state_probe(features, labels, shuffle_labels=True, seed=5))
    assert real > 0.95, f"a probe on near-exact features should score high, got {real:.3f}"
    assert shuffled < 0.4, f"with the labels shuffled the same features should be near chance (0.25), got {shuffled:.3f}"
    print("All tests in `test_shuffled_probe_is_at_chance` passed!")


def _two_caches(sol):
    t.manual_seed(5)
    model = sol.TinyMambaStateClassifier(num_states=4).eval()
    source, donor, position = sol.make_matched_state_pair()
    return model, source, donor, position


def test_cache_edits(
    cache_after_position: Callable | None = None,
    transplant_ssm_state: Callable | None = None,
    matched_random_state_edit: Callable | None = None,
):
    sol = _solutions()
    cache_after_position = cache_after_position or sol.cache_after_position
    transplant_ssm_state = transplant_ssm_state or sol.transplant_ssm_state
    matched_random_state_edit = matched_random_state_edit or sol.matched_random_state_edit
    model, source, donor, position = _two_caches(sol)
    cache_s = cache_after_position(model, source, position)
    cache_d = cache_after_position(model, donor, position)
    # the cache after the whole prefix equals the state a full pass ends in
    with t.inference_mode():
        _, full = model.backbone(source[:, : position + 1], use_cache=True)
    t.testing.assert_close(cache_s[0].ssm_state, full[0].ssm_state, atol=1e-5, rtol=1e-5, msg="cache_after_position should match a full pass over the prefix")
    t.testing.assert_close(cache_s[0].conv_state, cache_d[0].conv_state, msg="the matched pair shares its convolution history")

    patched = transplant_ssm_state(cache_s, cache_d)
    t.testing.assert_close(patched[0].ssm_state, cache_d[0].ssm_state, msg="the transplant should carry the donor's recurrent state")
    t.testing.assert_close(patched[0].conv_state, cache_s[0].conv_state, msg="and keep the source's convolution history")
    assert not t.allclose(patched[0].ssm_state, cache_s[0].ssm_state), "the transplant must change the state"

    edit = matched_random_state_edit(cache_s, cache_d, seed=0)
    wanted = (cache_d[0].ssm_state - cache_s[0].ssm_state).norm()
    got = (edit[0].ssm_state - cache_s[0].ssm_state).norm()
    t.testing.assert_close(got, wanted, atol=1e-5, rtol=1e-4, msg=f"the random edit should have exactly the transplant's norm {float(wanted):.4f}; got {float(got):.4f}")
    assert not t.allclose(edit[0].ssm_state, cache_d[0].ssm_state), "the random edit must not be the transplant"
    again = matched_random_state_edit(cache_s, cache_d, seed=0)
    other = matched_random_state_edit(cache_s, cache_d, seed=1)
    t.testing.assert_close(again[0].ssm_state, edit[0].ssm_state, msg="the same seed should give the same edit")
    assert not t.allclose(other[0].ssm_state, edit[0].ssm_state), "another seed should give another direction"
    t.testing.assert_close(edit[0].conv_state, cache_s[0].conv_state, msg="keep the source's convolution history")
    print("All tests in `test_cache_edits` passed!")


def test_continue_from_cache(continue_from_cache: Callable | None = None):
    sol = _solutions()
    continue_from_cache = continue_from_cache or sol.continue_from_cache
    model, source, _, position = _two_caches(sol)
    cache = sol.cache_after_position(model, source, position)
    suffix = source[:, position + 1 :]
    with t.inference_mode():
        out = continue_from_cache(model, suffix, cache)
        full = model(source)[:, position + 1 :]
    assert out.shape == (1, suffix.shape[1], 4), f"one logit vector per suffix token; got {tuple(out.shape)}"
    t.testing.assert_close(out, full, atol=1e-5, rtol=1e-5, msg="continuing from the true cache should equal the full forward pass")
    print("All tests in `test_continue_from_cache` passed!")


def test_state_transplant_matches_donor_dynamics(run_state_transplant: Callable | None = None, make_matched_state_pair: Callable | None = None):
    sol = _solutions()
    run_state_transplant = run_state_transplant or sol.run_state_transplant
    make_matched_state_pair = make_matched_state_pair or sol.make_matched_state_pair
    t.manual_seed(5)
    model = sol.TinyMambaStateClassifier(num_states=4).eval()
    source, donor, edit_position = make_matched_state_pair()
    result = run_state_transplant(model, source, donor, edit_position, random_seed=0)
    for key in ("source", "targeted", "random"):
        assert f"{key}_logits" in result and f"{key}_match" in result, f"the result needs `{key}_logits` and `{key}_match`"
    t.testing.assert_close(
        result["targeted_logits"],
        model(donor)[:, edit_position + 1 :],
        atol=1e-5,
        rtol=1e-5,
        msg=(
            "with identical convolutional history and suffix, transplanting the donor SSM "
            "state should exactly reproduce the donor's continuation logits"
        ),
    )
    assert not t.allclose(result["random_logits"], result["targeted_logits"]), (
        "A matched-norm random edit should not reproduce the donor continuation; check that the random direction is independent of the donor state."
    )
    donor_depth = t.where(donor.bool(), 1, -1).cumsum(-1)[:, edit_position + 1 :]
    t.testing.assert_close(result["donor_depth"], donor_depth, msg="`donor_depth` is the donor's exact depth on the suffix")
    expected = float(result["targeted_logits"].argmax(-1).eq(donor_depth).float().mean())
    assert abs(result["targeted_match"] - expected) < 1e-6, "`targeted_match` is the fraction of suffix positions whose top prediction is the donor's depth"
    print("All tests in `test_state_transplant_matches_donor_dynamics` passed!")


def test_find_confident_errors_orders_real_mistakes(find_confident_errors: Callable | None = None):
    find_confident_errors = find_confident_errors or _solutions().find_confident_errors
    tokens = t.tensor([[1, 1, 0, 1]])
    labels = t.tensor([[1, 2, 1, 2]])
    logits = t.tensor([[[5.0, 1.0, 0.0], [0.0, 0.0, 6.0], [0.0, 4.0, 1.0], [0.0, 4.0, 3.0]]])
    records = find_confident_errors(tokens, labels, logits, k=2)
    positions = [record["position"] for record in records]
    assert positions == [0, 3], (
        f"Keep only wrong predictions and sort them by confidence; expected positions [0, 3], got {positions}. "
        "(Position 1 is right and very confident, so it must not appear.)"
    )
    assert records[0]["prefix"] == "(", f"Each record keeps the exact prefix ending at its position; expected '(', got {records[0]['prefix']!r}."
    assert records[1]["prefix"] == "(()(", f"expected '(()(', got {records[1]['prefix']!r}."
    assert records[0]["confidence"] >= records[1]["confidence"], "Confident errors come in descending confidence order."
    assert (records[0]["true_depth"], records[0]["predicted_depth"]) == (1, 0), "record the true and the predicted depth"
    print("All tests in `test_find_confident_errors_orders_real_mistakes` passed!")
