"""Tests for [9.6] Model Editing with ROME and MEMIT.

Each test checks your function against an independent implementation (an explicit loop, a generic solver, or a hand-worked
example) rather than against the solution. Tests that need a model take one as an argument: the notebook passes GPT-2
Medium, and `tests/test_lesson_9_6_*` passes a tiny random model with GPT-2's tokenizer.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Callable

import torch as t

# ---------------------------------------------------------------------------------------------
# 1. The MLP as a memory
# ---------------------------------------------------------------------------------------------


def test_minimum_norm_rank_one_update(minimum_norm_rank_one_update: Callable):
    # A 3 x 2 example worked by hand: k W = [1*1 - 2*0 + 0.5*2, 1*2 - 2*(-1) + 0.5*0.5] = [2, 4.25]
    weight = t.tensor([[1.0, 2.0], [0.0, -1.0], [2.0, 0.5]], dtype=t.float64)
    key = t.tensor([1.0, -2.0, 0.5], dtype=t.float64)
    desired = t.tensor([-3.0, 4.0], dtype=t.float64)
    delta = minimum_norm_rank_one_update(weight, key, desired)
    assert delta.shape == weight.shape, f"The update should have the weight's shape {tuple(weight.shape)}, got {tuple(delta.shape)}"
    expected = t.outer(key, t.tensor([-5.0, -0.25], dtype=t.float64)) / 5.25
    t.testing.assert_close(delta, expected, msg="Wrong update on the 3 x 2 example")
    t.testing.assert_close(key @ (weight + delta), desired, msg="key @ (weight + delta) should equal the desired value")

    # Independent oracle: write k @ delta = r as a linear system in the entries of delta, take the pinv solution
    generator = t.Generator().manual_seed(31)
    weight = t.randn(5, 3, generator=generator, dtype=t.float64)
    key = t.randn(5, generator=generator, dtype=t.float64)
    desired = t.randn(3, generator=generator, dtype=t.float64)
    A = t.kron(key[None], t.eye(3, dtype=t.float64))  # (3, 15): row j picks sum_i key_i delta_ij
    oracle = (t.linalg.pinv(A) @ (desired - key @ weight)).reshape(5, 3)
    t.testing.assert_close(minimum_norm_rank_one_update(weight, key, desired), oracle,
                           msg="Your update isn't the minimum-norm solution")

    try:
        minimum_norm_rank_one_update(t.zeros(3, 2), t.zeros(3), t.ones(2))
    except ValueError:
        pass
    else:
        raise AssertionError("A zero key should raise a ValueError")
    print("All tests in `test_minimum_norm_rank_one_update` passed!")


def _spd(d: int, seed: int) -> t.Tensor:
    generator = t.Generator().manual_seed(seed)
    A = t.randn(3 * d, d, generator=generator, dtype=t.float64)
    return A.T @ A / (3 * d) + 0.1 * t.eye(d, dtype=t.float64)


def test_covariance_preconditioned_key(covariance_preconditioned_key: Callable):
    cov = _spd(5, 4)
    generator = t.Generator().manual_seed(5)
    key = t.randn(5, generator=generator, dtype=t.float64)
    keys = t.randn(3, 5, generator=generator, dtype=t.float64)
    out = covariance_preconditioned_key(key, cov)
    assert out.shape == (5,), f"One key of shape (5,) should give shape (5,), got {tuple(out.shape)}"
    t.testing.assert_close(cov @ out, key, msg="C @ result should equal the key")
    out = covariance_preconditioned_key(keys, cov)
    assert out.shape == (3, 5), f"A batch of shape (3, 5) should give shape (3, 5), got {tuple(out.shape)}"
    for i in range(3):
        t.testing.assert_close(cov @ out[i], keys[i], msg="Each row should be C^-1 times the matching key")
    print("All tests in `test_covariance_preconditioned_key` passed!")


def test_rome_update(rome_update: Callable):
    d_in, d_out = 6, 4
    generator = t.Generator().manual_seed(5)
    weight = t.randn(d_in, d_out, generator=generator, dtype=t.float64)
    bias = t.randn(d_out, generator=generator, dtype=t.float64)
    key = t.randn(d_in, generator=generator, dtype=t.float64)
    desired = t.randn(d_out, generator=generator, dtype=t.float64)
    cov = _spd(d_in, 6)

    delta = rome_update(weight, key, desired, cov, bias)
    assert delta.shape == (d_in, d_out), f"Expected shape {(d_in, d_out)}, got {tuple(delta.shape)}"
    t.testing.assert_close(key @ (weight + delta) + bias, desired,
                           msg="After the update, key @ W + bias should equal the desired output (did you forget the bias?)")
    assert t.linalg.matrix_rank(delta) == 1, "The update should have rank one"
    # Optimality: solve the constrained problem min tr(D^T C D) s.t. key @ D = residual directly, column by column,
    # from its KKT system [[2C, key], [key^T, 0]] [d; lam] = [0; residual_j]
    residual = desired - (key @ weight + bias)
    kkt = t.zeros(d_in + 1, d_in + 1, dtype=t.float64)
    kkt[:d_in, :d_in], kkt[:d_in, d_in], kkt[d_in, :d_in] = 2 * cov, key, key
    rhs = t.zeros(d_in + 1, d_out, dtype=t.float64)
    rhs[d_in] = residual
    optimum = t.linalg.solve(kkt, rhs)[:d_in]
    t.testing.assert_close(delta, optimum, msg="Your update satisfies the constraint but doesn't minimise tr(delta^T C delta)")
    # With C = I and no bias it's the minimum-norm write
    plain = rome_update(weight, key, desired, t.eye(d_in, dtype=t.float64))
    t.testing.assert_close(plain, t.outer(key, desired - key @ weight) / (key @ key),
                           msg="With C = I and no bias, the update should be the minimum-norm write")
    print("All tests in `test_rome_update` passed!")


# ---------------------------------------------------------------------------------------------
# 2. Causal tracing
# ---------------------------------------------------------------------------------------------


class _StubTokenizer:
    """Returns fixed offsets, to test edge cases a real tokenizer rarely produces."""

    def __init__(self, offsets):
        self.offsets = offsets

    def __call__(self, text, return_offsets_mapping=False):
        return {"offset_mapping": self.offsets}


def test_locate_subject_tokens(locate_subject_tokens: Callable, tokenizer):
    cases = [
        ("The mother tongue of Danielle Darrieux is", "Danielle Darrieux"),
        ("Danielle Darrieux's mother tongue is", "Danielle Darrieux"),
        ("Shayna does this and Yossel goes still and dies. Danielle Darrieux, a native", "Danielle Darrieux"),
        ("The Louvre is in the city of", "The Louvre"),
        ("Where is Toko Yasuda from? Toko Yasuda", "Toko Yasuda"),
    ]
    for prompt, subject in cases:
        start = prompt.index(subject)
        before = prompt[:start].rstrip(" ")
        n_before = len(tokenizer(before)["input_ids"])
        n_through = len(tokenizer(prompt[: start + len(subject)])["input_ids"])
        expected = list(range(n_before, n_through))
        got = locate_subject_tokens(tokenizer, prompt, subject)
        assert got == expected, f"{prompt!r}, subject {subject!r}: expected positions {expected}, got {got}"
    # Empty spans (special tokens) never belong to the subject, even inside its character range
    stub = _StubTokenizer([(0, 0), (0, 3), (3, 7), (5, 5), (7, 10), (10, 13)])
    got = locate_subject_tokens(stub, "The Louvre is", "Louvre")
    assert got == [2, 4], f"With offsets {stub.offsets} and subject span (4, 10), expected [2, 4], got {got}"
    print("All tests in `test_locate_subject_tokens` passed!")


def test_capture_mlp_outputs(capture_mlp_outputs: Callable, model):
    tokens = model.to_tokens("The Eiffel Tower is in the city of")
    out = capture_mlp_outputs(model, tokens)
    n_layers, seq, d_model = model.cfg.n_layers, tokens.shape[1], model.cfg.d_model
    assert out.shape == (n_layers, seq, d_model), f"Expected shape {(n_layers, seq, d_model)}, got {tuple(out.shape)}"
    # Independent check: recompute each MLP's output from its own input
    _, cache = model.run_with_cache(tokens)
    for layer in range(n_layers):
        mlp = model.blocks[layer].mlp
        expected = mlp(model.blocks[layer].ln2(cache[f"blocks.{layer}.hook_resid_mid"]))[0]
        t.testing.assert_close(out[layer], expected, atol=1e-3, rtol=1e-3,
                               msg=f"Layer {layer}: this isn't the MLP's output")
    print("All tests in `test_capture_mlp_outputs` passed!")


@t.no_grad()
def _restored_probability(model, tokens, subject, target_id, noise_sample, layer, position):
    """One restored run, written as plainly as possible: clean pass, then a noised pass with one site put back
    (or nothing put back, if layer is None)."""
    if layer is not None:
        _, cache = model.run_with_cache(tokens, names_filter=f"blocks.{layer}.hook_mlp_out")
        clean = cache[f"blocks.{layer}.hook_mlp_out"][0, position].clone()

    def add_noise(embed, hook):
        for j, p in enumerate(subject):
            embed[0, p] = embed[0, p] + noise_sample[j]
        return embed

    def restore(out, hook):
        out[0, position] = clean
        return out

    hooks = [("hook_embed", add_noise)]
    if layer is not None:
        hooks.append((f"blocks.{layer}.hook_mlp_out", restore))
    logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
    return logits[0, -1].softmax(-1)[target_id].item()


def test_activation_patching_mlp_grid(activation_patching_mlp_grid: Callable, model):
    tokens = model.to_tokens("The Eiffel Tower is in the city of")
    subject = [1, 2, 3]
    target_id = int(model(tokens)[0, -1].argmax())
    generator = t.Generator().manual_seed(0)
    noise = 0.3 * t.randn(3, len(subject), model.cfg.d_model, generator=generator).to(tokens.device)
    grid, p_noise = activation_patching_mlp_grid(model, tokens, subject, target_id, noise)
    n_layers, seq = model.cfg.n_layers, tokens.shape[1]
    assert grid.shape == (n_layers, seq), f"grid should have shape (n_layers, seq) = {(n_layers, seq)}, got {tuple(grid.shape)}"
    expected_noise = sum(_restored_probability(model, tokens, subject, target_id, n, None, None) for n in noise) / 3
    assert math.isclose(p_noise, expected_noise, rel_tol=1e-2, abs_tol=1e-8), (
        f"p_noise should be P(target) averaged over the noised runs: expected {expected_noise:.5f}, got {p_noise:.5f}"
    )
    cells = [(0, 0), (0, 3), (n_layers // 2, 2), (n_layers - 1, 3), (n_layers - 1, seq - 1), (1, seq - 2)]
    for layer, pos in cells:
        expected = sum(_restored_probability(model, tokens, subject, target_id, n, layer, pos) for n in noise) / 3
        assert math.isclose(grid[layer, pos].item(), expected, rel_tol=1e-2, abs_tol=1e-8), (
            f"grid[{layer}, {pos}] should be P(target) with layer {layer}'s MLP output restored at position {pos}, averaged "
            f"over the noise samples: expected {expected:.5f}, got {grid[layer, pos].item():.5f}"
        )
    print("All tests in `test_activation_patching_mlp_grid` passed!")


# ---------------------------------------------------------------------------------------------
# 3. ROME
# ---------------------------------------------------------------------------------------------


def test_estimate_key_covariance(estimate_key_covariance: Callable, model):
    texts = ["The Louvre is a museum in Paris.", "Hello", "A much longer sentence about nothing in particular at all."]
    layers = [0, model.cfg.n_layers - 1]
    cov = estimate_key_covariance(model, layers, texts, max_tokens=8, batch_size=2)
    d = model.cfg.d_mlp
    assert cov.shape == (2, d, d), f"Expected shape (n_layers, d_mlp, d_mlp) = {(2, d, d)}, got {tuple(cov.shape)}"
    # Oracle: one text at a time, no padding at all
    for i, layer in enumerate(layers):
        total, n = t.zeros(d, d, device=cov.device), 0
        for text in texts:
            tokens = model.to_tokens(text)[:, :8]
            _, cache = model.run_with_cache(tokens)
            keys = cache[f"blocks.{layer}.mlp.hook_post"][0]
            total += keys.T @ keys
            n += keys.shape[0]
        t.testing.assert_close(cov[i], total / n, atol=1e-3, rtol=1e-2,
                               msg=f"Layer {layer}: wrong second moment (are padding tokens excluded, and is it uncentred?)")
    print("All tests in `test_estimate_key_covariance` passed!")


def test_extract_mlp_keys_and_values(extract_mlp_keys_and_values: Callable, model):
    prompts = ["The Louvre is in", "Danielle Darrieux's mother tongue is", "Hi"]
    seqs = [model.to_tokens(p)[0].tolist() for p in prompts]
    tokens = t.full((3, max(map(len, seqs))), model.tokenizer.eos_token_id, device=model.cfg.device)
    for i, s in enumerate(seqs):
        tokens[i, : len(s)] = t.tensor(s)
    positions = t.tensor([2, 4, 1], device=model.cfg.device)
    layer = model.cfg.n_layers // 2
    keys, values = extract_mlp_keys_and_values(model, tokens, positions, layer)
    assert keys.shape == (3, model.cfg.d_mlp), f"keys should have shape (3, d_mlp), got {tuple(keys.shape)}"
    assert values.shape == (3, model.cfg.d_model), f"values should have shape (3, d_model), got {tuple(values.shape)}"
    mlp = model.blocks[layer].mlp
    t.testing.assert_close(values, keys @ mlp.W_out + mlp.b_out, atol=1e-3, rtol=1e-3,
                           msg="values should equal keys @ W_out + b_out: are your keys the post-GELU activations?")
    for i, s in enumerate(seqs):
        _, cache = model.run_with_cache(t.tensor([s], device=model.cfg.device))
        t.testing.assert_close(keys[i], cache[f"blocks.{layer}.mlp.hook_post"][0, positions[i]], atol=1e-3, rtol=1e-3,
                               msg=f"Prompt {i}: wrong key (wrong layer or position?)")
    print("All tests in `test_extract_mlp_keys_and_values` passed!")


def test_random_prefix_keys(random_prefix_keys: Callable, model, locate_subject_tokens: Callable, Request):
    requests = [Request("{} is in the city of", "The Louvre", "Rome", "Paris"),
                Request("The mother tongue of {} is", "Danielle Darrieux", "English", "French")]
    prefixes = ["", "It was a sunny day. ", "Therefore, "]
    layer = 1
    keys = random_prefix_keys(model, requests, layer, prefixes)
    last_keys = random_prefix_keys(model, requests, layer, prefixes, position="last")
    assert keys.shape == (2, model.cfg.d_mlp), f"Expected shape (n_requests, d_mlp) = {(2, model.cfg.d_mlp)}, got {tuple(keys.shape)}"
    assert last_keys.shape == keys.shape, 'Changing position to "last" should preserve the shape'
    for i, req in enumerate(requests):
        expected = 0
        expected_last = 0
        for prefix in prefixes:
            text = prefix + req.text
            position = locate_subject_tokens(model.tokenizer, text, req.subject)[-1]
            _, cache = model.run_with_cache(model.to_tokens(text))
            post = cache[f"blocks.{layer}.mlp.hook_post"]
            expected = expected + post[0, position] / len(prefixes)
            expected_last = expected_last + post[0, -1] / len(prefixes)
        t.testing.assert_close(keys[i], expected, atol=1e-3, rtol=1e-3,
                               msg=f"Request {i}: should be the mean over prefixes of the key at the subject's last token")
        t.testing.assert_close(
            last_keys[i], expected_last, atol=1e-3, rtol=1e-3,
            msg=f'Request {i}: with position="last", average over the last token of each unpadded prompt.',
        )
    print("All tests in `test_random_prefix_keys` passed!")


def _oracle_value_delta(model, batch, layer, reference_norm, steps, lr, kl_weight, weight_decay, clamp_factor):
    """The same objective computed with hooks and full logits, one request at a time."""
    n = batch.n_requests
    deltas = []
    for i in range(n):
        rows = (batch.owner == i).nonzero().squeeze(-1)
        context_rows = rows[rows < batch.n_context]
        kl_row = batch.n_context + i
        delta = t.zeros(model.cfg.d_model, device=batch.tokens.device, requires_grad=True)
        opt = t.optim.Adam([delta], lr=lr)

        def run_with_delta(row):
            """Logits of one row with delta added to the residual stream after `layer`, at the row's edit position."""

            def add_delta(resid, hook):
                add = t.zeros_like(resid)
                add[0, batch.edit_pos[row]] = delta
                return resid + add

            return model.run_with_hooks(batch.tokens[row : row + 1], fwd_hooks=[
                (f"blocks.{layer}.hook_resid_post", add_delta)])[0]

        with t.no_grad():
            base = model(batch.tokens[kl_row : kl_row + 1])[0, batch.kl_last[i]].log_softmax(-1)
        for _ in range(steps):
            row_nlls = []
            for row in context_rows.tolist():
                logits = run_with_delta(row)
                mine = (batch.target_rows == row).nonzero().squeeze(-1)
                logp = logits[batch.target_pos[mine]].log_softmax(-1)
                row_nlls.append(-logp.gather(-1, batch.target_ids[mine][:, None]).mean())
            nll = t.stack(row_nlls).mean()
            kl_logits = run_with_delta(kl_row)[batch.kl_last[i]]
            kl = (base.exp() * (base - kl_logits.log_softmax(-1))).sum()
            loss = nll + kl_weight * kl + weight_decay * delta.norm() ** 2 / reference_norm[i] ** 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            with t.no_grad():
                if delta.norm() > clamp_factor * reference_norm[i]:
                    delta.mul_(clamp_factor * reference_norm[i] / delta.norm())
        deltas.append(delta.detach())
    return t.stack(deltas)


def test_optimize_value_delta(optimize_value_delta: Callable, model, build_value_batch: Callable, locate_subject_tokens: Callable, Request):
    requests = [Request("{} is in the city of", "The Louvre", "Rio de Janeiro", "Paris"),
                Request("The mother tongue of {} is", "Danielle Darrieux", "Brazilian Portuguese", "French")]
    prefixes = ["", "It was a sunny day. "]
    if str(model.cfg.device) != "cpu":
        # Adam's first steps turn tiny GPU rounding differences into large ones, so compare the two trajectories on the CPU
        model = copy.deepcopy(model).to("cpu")
        model.cfg.device = "cpu"
    layer = model.cfg.n_layers // 2
    batch = build_value_batch(model, requests, prefixes, locate_subject_tokens)
    reference_norm = t.tensor([3.0, 0.05], device=model.cfg.device)  # the second is small, so its clamp binds
    kwargs = dict(steps=3, lr=0.5, kl_weight=0.5, weight_decay=0.1, clamp_factor=4.0)
    delta, nll = optimize_value_delta(model, batch, layer, reference_norm, **kwargs)
    assert delta.shape == (2, model.cfg.d_model), f"delta should have shape (n_requests, d_model), got {tuple(delta.shape)}"
    assert nll.shape == (2,), f"nll should have shape (n_requests,), got {tuple(nll.shape)}"
    assert not delta.requires_grad, "Return a detached delta"
    norms = delta.norm(dim=-1)
    assert norms[1] <= 4.0 * 0.05 * (1 + 1e-4), f"delta's norm should be clamped to clamp_factor * reference_norm, got {norms[1]:.4f} > 0.2"
    expected = _oracle_value_delta(model, batch, layer, reference_norm, **kwargs)
    gap = ((delta - expected).norm(dim=-1) / expected.norm(dim=-1)).max().item()
    assert gap < 0.02, f"Your delta differs from a step-by-step implementation of the same objective (relative gap {gap:.3f})"
    print("All tests in `test_optimize_value_delta` passed!")


def test_make_same_norm_random_rank_one(make_same_norm_random_rank_one: Callable):
    a = make_same_norm_random_rank_one((7, 5), 3.5, seed=1)
    b = make_same_norm_random_rank_one((7, 5), 3.5, seed=1)
    c = make_same_norm_random_rank_one((7, 5), 3.5, seed=2)
    assert a.shape == (7, 5), f"Expected shape (7, 5), got {tuple(a.shape)}"
    assert math.isclose(a.norm().item(), 3.5, rel_tol=1e-5), f"The Frobenius norm should be 3.5, got {a.norm().item():.5f}"
    assert t.linalg.matrix_rank(a) == 1, "The update should have rank one"
    assert t.equal(a, b), "The same seed should give the same update"
    assert not t.allclose(a, c), "Different seeds should give different updates"
    print("All tests in `test_make_same_norm_random_rank_one` passed!")


def test_temporary_mlp_weight_edit(temporary_mlp_weight_edit: Callable):
    W_out = t.nn.Parameter(t.randn(4, 3), requires_grad=False)
    b_out = t.nn.Parameter(t.randn(3), requires_grad=False)
    model = SimpleNamespace(blocks=[SimpleNamespace(mlp=SimpleNamespace(W_out=W_out, b_out=b_out))])
    original, original_bias = W_out.detach().clone(), b_out.detach().clone()
    delta = t.arange(12, dtype=t.float32).reshape(4, 3) / 10
    try:
        with temporary_mlp_weight_edit(model, 0, delta):
            t.testing.assert_close(W_out.data, original + delta, msg="Inside the context, W_out should be W_out + delta")
            raise RuntimeError("deliberate failure inside the edit")
    except RuntimeError as e:
        if "deliberate" not in str(e):
            raise
    t.testing.assert_close(W_out.data, original, rtol=0, atol=0, msg="W_out should be restored exactly, even after an exception")
    t.testing.assert_close(b_out.data, original_bias, rtol=0, atol=0, msg="The bias should never change")
    try:
        with temporary_mlp_weight_edit(model, 0, t.zeros(3, 4)):
            pass
    except ValueError:
        pass
    else:
        raise AssertionError("A delta whose shape doesn't match W_out (e.g. transposed) should raise a ValueError")
    t.testing.assert_close(W_out.data, original, rtol=0, atol=0)
    print("All tests in `test_temporary_mlp_weight_edit` passed!")


def test_continuation_logprobs(continuation_logprobs: Callable, model):
    prompts = ["The Louvre is in", "The mother tongue of Danielle Darrieux is", "Hi"]
    targets = ["Paris", "Brazilian Portuguese", "there, how are you"]
    out = continuation_logprobs(model, prompts, targets)
    assert out.shape == (3,), f"Expected one number per prompt, shape (3,), got {tuple(out.shape)}"
    for i, (prompt, target) in enumerate(zip(prompts, targets)):
        p_ids = model.to_tokens(prompt)[0]
        t_ids = model.to_tokens(" " + target, prepend_bos=False)[0]
        logp = model(t.cat([p_ids, t_ids])[None])[0].log_softmax(-1)
        expected = sum(logp[len(p_ids) - 1 + j, tok].item() for j, tok in enumerate(t_ids)) / len(t_ids)
        assert math.isclose(out[i].item(), expected, rel_tol=1e-2, abs_tol=1e-2), (
            f"{prompt!r} + {target!r}: expected the mean log-prob over the target's {len(t_ids)} tokens, {expected:.4f}, "
            f"got {out[i].item():.4f}"
        )

    # An edit reaches this score through fwd_hooks. Replace the final residual with a known vector.
    def zero_residual(resid, hook):
        return t.zeros_like(resid)

    hooks = [(f"blocks.{model.cfg.n_layers - 1}.hook_resid_post", zero_residual)]
    edited = continuation_logprobs(model, prompts, targets, fwd_hooks=hooks)
    zero = model.W_E.new_zeros(1, 1, model.cfg.d_model)
    logp = model.unembed(model.ln_final(zero))[0, 0].log_softmax(-1)
    for i, target in enumerate(targets):
        ids = model.to_tokens(" " + target, prepend_bos=False)[0]
        expected = logp[ids].mean().item()
        assert math.isclose(edited[i].item(), expected, rel_tol=1e-3, abs_tol=1e-3), (
            f"{target!r}: check that you pass fwd_hooks to the model when scoring an edited continuation."
        )
    print("All tests in `test_continuation_logprobs` passed!")


def test_efficacy_scores(efficacy_scores: Callable):
    # request 0 has 4 prompts (3 successes), request 1 has 1 prompt (no success): per-request mean is (0.75 + 0) / 2
    new = t.tensor([-1.0, -2.0, -0.5, -3.0, -4.0])
    true = t.tensor([-2.0, -1.0, -0.6, -3.5, -1.0])
    owner = t.tensor([0, 0, 0, 0, 1])
    got = efficacy_scores(new, true, owner)
    assert math.isclose(got, 0.375), (
        f"Expected 0.375: average success within each request first (0.75 and 0), then across requests. Got {got}"
    )
    got = efficacy_scores(t.tensor([-0.9]), t.tensor([-0.1]), t.tensor([0]))
    assert got == 0.0, "Success means P(new) > P(true), whatever their absolute size"
    print("All tests in `test_efficacy_scores` passed!")


def test_neighbourhood_specificity(neighbourhood_specificity: Callable):
    new = t.tensor([-1.0, -2.0, -0.5, -3.0, -4.0])
    true = t.tensor([-2.0, -1.0, -0.6, -3.5, -1.0])
    owner = t.tensor([0, 0, 0, 0, 1])
    got = neighbourhood_specificity(new, true, owner)
    assert math.isclose(got, 0.625), (
        f"Expected 0.625: a neighbour is fine if P(true) > P(new); request 0 has 1 of 4, request 1 has 1 of 1. Got {got}"
    )
    print("All tests in `test_neighbourhood_specificity` passed!")


def test_ngram_entropy(ngram_entropy: Callable):
    assert math.isclose(ngram_entropy("a b c d e"), (2 / 3 * 2.0 + 4 / 3 * math.log2(3)) / 2, rel_tol=1e-6), (
        "5 distinct words: 4 distinct bigrams (2 bits) and 3 distinct trigrams (log2(3) bits), weighted 2/3 and 4/3"
    )
    got = ngram_entropy("the the the the the the")
    assert got == 0.0, f"A text repeating one word has zero n-gram entropy, got {got}"
    # bigrams of "a b a b a": (a b) x2, (b a) x2 -> 1 bit; trigrams (a b a) x2, (b a b) x1 -> H(2/3, 1/3)
    h3 = -(2 / 3 * math.log2(2 / 3) + 1 / 3 * math.log2(1 / 3))
    assert math.isclose(ngram_entropy("a b a b a"), (2 / 3 * 1.0 + 4 / 3 * h3) / 2, rel_tol=1e-6), (
        "Entropy should use the frequencies of the n-grams, in bits"
    )
    print("All tests in `test_ngram_entropy` passed!")


# ---------------------------------------------------------------------------------------------
# 4. Tracing vs editing
# ---------------------------------------------------------------------------------------------


def test_r2_gain_from_tracing(r2_gain_from_tracing: Callable):
    generator = t.Generator().manual_seed(0)
    n_facts, n_layers = 40, 6
    layer = t.arange(n_layers).repeat(n_facts)
    # Success depends only on the layer; tracing effect also depends on the layer, plus noise unrelated to success
    success = (layer == 2).float() * 0.5 + 0.1 * t.randn(len(layer), generator=generator)
    effect = (layer == 2).float() * 0.3 + 0.1 * t.randn(len(layer), generator=generator)
    r2_layer, r2_both = r2_gain_from_tracing(layer, effect, success)
    assert 0.8 < r2_layer < 1, f"Layer alone explains most of this success: expected R^2 in (0.8, 1), got {r2_layer:.3f}"
    assert 0 <= r2_both - r2_layer < 0.02, (
        f"Here the tracing effect adds almost nothing once the layer is known (expected a gain under 0.02), got "
        f"{r2_both - r2_layer:.3f}. Did you regress on the tracing effect alone?"
    )
    # Now success depends on the tracing effect within each layer
    success = effect * 2 + 0.01 * t.randn(len(layer), generator=generator)
    r2_layer, r2_both = r2_gain_from_tracing(layer, effect, success)
    assert r2_both > 0.95 and r2_both - r2_layer > 0.1, f"Here tracing should add a lot: got {r2_layer:.3f} -> {r2_both:.3f}"
    print("All tests in `test_r2_gain_from_tracing` passed!")


# ---------------------------------------------------------------------------------------------
# 5. MEMIT
# ---------------------------------------------------------------------------------------------


def test_memit_layer_delta(memit_layer_delta: Callable):
    generator = t.Generator().manual_seed(0)
    n, d_in, d_out = 5, 8, 3
    keys = t.randn(n, d_in, generator=generator, dtype=t.float64)
    residuals = t.randn(n, d_out, generator=generator, dtype=t.float64)
    cov = _spd(d_in, 1)
    lam = 0.7
    delta = memit_layer_delta(keys, residuals, cov, lam)
    assert delta.shape == (d_in, d_out), f"Expected shape (d_in, d_out) = {(d_in, d_out)}, got {tuple(delta.shape)}"
    # Oracle: ridge-style least squares as one stacked system [K; sqrt(lam) C^(1/2)] D = [R; 0]
    evals, evecs = t.linalg.eigh(cov)
    root = evecs @ t.diag(evals.sqrt()) @ evecs.T
    A = t.cat([keys, math.sqrt(lam) * root])
    B = t.cat([residuals, t.zeros(d_in, d_out, dtype=t.float64)])
    expected = t.linalg.lstsq(A, B).solution
    t.testing.assert_close(delta, expected, msg="Wrong solution to min ||K D - R||^2 + lam tr(D^T C D)")
    # With lam -> 0 and fewer facts than key dimensions, every fact is written exactly
    tiny = memit_layer_delta(keys, residuals, cov, 1e-9)
    t.testing.assert_close(keys @ tiny, residuals, atol=1e-5, rtol=1e-5, msg="With lam ~ 0 the update should fit every residual")
    print("All tests in `test_memit_layer_delta` passed!")


def test_memit_targets(memit_targets: Callable, model, Request, subject_resid: Callable):
    requests = [Request("{} is in the city of", "The Louvre", "Rome", "Paris"),
                Request("The mother tongue of {} is", "Danielle Darrieux", "English", "French")]
    layer = model.cfg.n_layers // 2
    h = subject_resid(model, requests, layer)
    z, _ = memit_targets(model, requests, layer, [""], steps=1, lr=0.0)
    assert z.shape == (2, model.cfg.d_model), f"z should have shape (n_requests, d_model), got {tuple(z.shape)}"
    t.testing.assert_close(z, h, atol=1e-3, rtol=1e-3,
                           msg="With a learning rate of zero, z should be the residual stream after the layer at the subject")
    z, nll = memit_targets(model, requests, layer, ["", "It was a sunny day. "], steps=5, clamp_factor=0.1)
    moved = (z - h).norm(dim=-1)
    assert (moved > 0).all(), "With optimisation steps, z should move away from h"
    assert (moved <= 0.1 * h.norm(dim=-1) * (1 + 1e-4)).all(), (
        "delta should be clipped relative to |h| (pass reference_norm = |h| and the clamp_factor through)"
    )
    print("All tests in `test_memit_targets` passed!")


def test_memit_update(memit_update: Callable, model, Request, subject_resid: Callable, random_prefix_keys: Callable,
                      memit_layer_delta: Callable):
    requests = [Request("{} is in the city of", "The Louvre", "Rome", "Paris"),
                Request("The mother tongue of {} is", "Danielle Darrieux", "English", "French")]
    layers = [0, 1]
    last = layers[-1]
    d = model.cfg.d_mlp
    covs = [t.eye(d, device=model.cfg.device) for _ in layers]
    backup = {layer: model.blocks[layer].mlp.W_out.data.clone() for layer in layers}
    try:
        start = subject_resid(model, requests, last)
        generator = t.Generator().manual_seed(0)
        z = start + 0.5 * t.randn(start.shape, generator=generator).to(start.device)
        # What the first layer's update should be: a 1/len(layers) share of the remaining residual
        keys0 = random_prefix_keys(model, requests, layers[0], [""])
        expected0 = memit_layer_delta(keys0.double(), ((z - start) / len(layers)).double(), covs[0].double(), 1e-3).float()
        deltas = memit_update(model, requests, layers, z, covs, [""], lam=1e-3)
        assert set(deltas) == set(layers), f"Return a dict with one update per layer, got keys {list(deltas)}"
        t.testing.assert_close(deltas[layers[0]], expected0, atol=1e-3, rtol=1e-2,
                               msg="The first layer should take a 1/len(layers) share of z - (current residual)")
        for layer in layers:
            t.testing.assert_close(model.blocks[layer].mlp.W_out.data, backup[layer] + deltas[layer],
                                   msg="memit_update should apply each layer's update to W_out in place")
        after = subject_resid(model, requests, last)
        t.testing.assert_close(after, z, atol=1e-2, rtol=1e-2,
                               msg="With a tiny lam and no prefixes, the last layer should land the residual on z")
    finally:
        for layer in layers:
            model.blocks[layer].mlp.W_out.data.copy_(backup[layer])
    print("All tests in `test_memit_update` passed!")
