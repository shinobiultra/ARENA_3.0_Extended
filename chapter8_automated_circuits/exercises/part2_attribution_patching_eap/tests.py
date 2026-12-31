"""Tests for [8.2] Attribution Patching and EAP.

Wherever possible these use independent oracles (TransformerLens's own patching functions, autograd identities,
hand-worked examples) rather than comparing against the solutions.
"""

import contextlib
import inspect
import io
from functools import partial
from typing import Callable

import numpy as np
import torch as t
import transformer_lens.patching as tl_patching
from scipy.stats import spearmanr
from transformer_lens import TransformerBridge


def _retain_grads(model: TransformerBridge, tokens: t.Tensor, metric_fn: Callable, names: list[str]):
    """Oracle forward/backward: retain_grad() on hooked activations (a different mechanism from backward hooks)."""
    stored = {}

    def make_differentiable(embed, hook):
        return embed.requires_grad_(True)

    def keep(act, hook, name):
        # Retain exactly this branch. The bridge can expose a reshaped view or a tensor shared with the residual path.
        act = act.clone()
        act.retain_grad()
        stored[name] = act
        return act

    hooks = [(name, partial(keep, name=name)) for name in names]
    with model.hooks(fwd_hooks=[("hook_embed", make_differentiable), *hooks]):
        value = metric_fn(model(tokens))
        value.backward()
    return value.item(), {n: a.detach() for n, a in stored.items()}, {n: a.grad.detach() for n, a in stored.items()}


def _ioi_metric(logits, answers):
    final = logits[:, -1]
    return final.gather(-1, answers[:, :1])[:, 0] - final.gather(-1, answers[:, 1:])[:, 0]


def _small_ioi(model: TransformerBridge):
    clean = model.to_tokens(["When Mary and John went to the store, John gave a drink to",
                             "When Tom and Anna went to the park, Anna gave a book to"])
    corrupt = model.to_tokens(["When Laura and Steve went to the store, Peter gave a drink to",
                               "When Kate and Paul went to the park, Henry gave a book to"])
    answers = model.to_tokens([" Mary", " John", " Tom", " Anna"], prepend_bos=False)[:, 0].reshape(2, 2)
    return clean, corrupt, answers


def test_ioi_metric(ioi_metric: Callable):
    logits = t.zeros(2, 3, 10)
    logits[0, -1, 4], logits[0, -1, 7] = 2.0, -1.0
    logits[1, -1, 1], logits[1, -1, 2] = 0.5, 1.5
    logits[0, 0, 4] = 100.0  # not the final position, should be ignored
    answers = t.tensor([[4, 7], [1, 2]])
    result = ioi_metric(logits, answers)
    assert result.shape == (2,), f"Expected one value per prompt (shape (2,)), got {tuple(result.shape)}"
    t.testing.assert_close(result, t.tensor([3.0, -1.0]), msg="Expected logit(IO) - logit(S) at the final position")
    print("All tests in `test_ioi_metric` passed!")


def test_get_cache_fwd_and_bwd(get_cache_fwd_and_bwd: Callable, model: TransformerBridge):
    clean, _, answers = _small_ioi(model)
    metric_fn = lambda logits: _ioi_metric(logits, answers).mean()
    final = f"blocks.{model.cfg.n_layers - 1}.hook_resid_post"
    names = ["blocks.3.attn.hook_z", final]
    value, acts, grads = get_cache_fwd_and_bwd(model, clean, metric_fn, names)
    assert isinstance(value, float), "The metric value should be returned as a float (use .item())"
    assert set(acts) == set(names) and set(grads) == set(names), f"Expected dicts with keys {names}"
    assert not acts[final].requires_grad and not grads[final].requires_grad, "Store detached tensors"
    # Oracle: differentiate ln_final + unembed applied to the cached final residual stream
    resid = acts[final].clone().requires_grad_(True)
    oracle_value = metric_fn(model.unembed(model.ln_final(resid)))
    (oracle_grad,) = t.autograd.grad(oracle_value, resid)
    assert abs(oracle_value.item() - value) < 1e-3, "The returned metric value doesn't match the clean run"
    t.testing.assert_close(grads[final], oracle_grad, atol=1e-5, rtol=1e-3)
    # And the z gradient should match an independent retain_grad() computation
    _, _, oracle_grads = _retain_grads(model, clean, metric_fn, ["blocks.3.attn.hook_z"])
    t.testing.assert_close(grads["blocks.3.attn.hook_z"], oracle_grads["blocks.3.attn.hook_z"], atol=1e-5, rtol=1e-3)
    assert all(p.grad is None for p in model.parameters()), "No parameter gradients should be accumulated"
    print("All tests in `test_get_cache_fwd_and_bwd` passed!")


def test_attribution_patch_heads(attribution_patch_heads: Callable, model: TransformerBridge):
    # Hand-made example: 1 layer, batch 1, pos 2, 2 heads, d_head 2
    name = "blocks.0.attn.hook_z"
    clean = {name: t.zeros(1, 2, 2, 2)}
    corrupt = {name: t.tensor([[[[1.0, 0.0], [0.0, 2.0]], [[1.0, 1.0], [0.0, 0.0]]]])}
    grads = {name: t.tensor([[[[3.0, 5.0], [7.0, 1.0]], [[1.0, -1.0], [4.0, 4.0]]]])}
    result = attribution_patch_heads(clean, grads, corrupt, 1)
    assert result.shape == (1, 2), f"Expected shape (n_layers, n_heads) = (1, 2), got {tuple(result.shape)}"
    t.testing.assert_close(result, t.tensor([[3.0 + 0.0, 2.0]]))
    # Identity: summed over heads, AP on hook_z equals AP on hook_attn_out (attn_out = sum_h z_h W_O^h + b_O)
    clean_tokens, corrupt_tokens, answers = _small_ioi(model)
    metric_fn = lambda logits: _ioi_metric(logits, answers).mean()
    names = [f"blocks.{l}.attn.hook_z" for l in range(model.cfg.n_layers)] + [f"blocks.{l}.hook_attn_out" for l in range(model.cfg.n_layers)]
    _, clean_acts, clean_grads = _retain_grads(model, clean_tokens, metric_fn, names)
    _, corrupt_cache = model.run_with_cache(corrupt_tokens, names_filter=lambda n: n in names)
    result = attribution_patch_heads(clean_acts, clean_grads, {n: corrupt_cache[n] for n in names}, model.cfg.n_layers)
    assert result.shape == (model.cfg.n_layers, model.cfg.n_heads)
    for layer in range(model.cfg.n_layers):
        n = f"blocks.{layer}.hook_attn_out"
        layer_ap = ((corrupt_cache[n] - clean_acts[n]) * clean_grads[n]).sum()
        t.testing.assert_close(result[layer].sum(), layer_ap, atol=1e-4, rtol=1e-3,
                               msg=f"Head scores in layer {layer} should add up to the AP score of hook_attn_out")
    print("All tests in `test_attribution_patch_heads` passed!")


def test_exact_patch_heads(exact_patch_heads: Callable, model: TransformerBridge, task):
    names = [f"blocks.{l}.attn.hook_z" for l in range(model.cfg.n_layers)]
    _, corrupt_cache = model.run_with_cache(task.corrupt_tokens)
    corrupt_acts = {n: corrupt_cache[n] for n in names}
    result = exact_patch_heads(model, task, corrupt_acts)
    assert result.shape == (model.cfg.n_layers, model.cfg.n_heads), f"Expected shape (layer, head), got {tuple(result.shape)}"
    with t.no_grad():
        clean_value = task.metric(model(task.clean_tokens), task.answers).mean()
    # Oracle: TransformerLens's own patching (it patches cache values into the run on the given tokens)
    with contextlib.redirect_stderr(io.StringIO()):
        expected = tl_patching.get_act_patch_attn_head_out_all_pos(
            model, task.clean_tokens, corrupt_cache, lambda logits: task.metric(logits, task.answers).mean() - clean_value
        )
    t.testing.assert_close(result.cpu().float(), expected.cpu().float(), atol=1e-3, rtol=1e-3)
    print("All tests in `test_exact_patch_heads` passed!")


def test_spearman_correlation(spearman_correlation: Callable):
    g = t.Generator().manual_seed(0)
    x, y = t.randn(50, generator=g), t.randn(50, generator=g)
    y = 0.6 * x + y
    assert abs(spearman_correlation(x, y) - spearmanr(x.numpy(), y.numpy())[0]) < 1e-5, "Doesn't match scipy's spearmanr"
    assert abs(spearman_correlation(x, x.exp()) - 1.0) < 1e-6, "A monotonic transformation should have rank correlation 1"
    assert abs(spearman_correlation(x, -x**3) + 1.0) < 1e-6, "A decreasing transformation should have rank correlation -1"
    m = t.randn(4, 5, generator=g)
    assert abs(spearman_correlation(m, m * 2) - 1.0) < 1e-6, "Should work on tensors of any shape (flatten first)"
    print("All tests in `test_spearman_correlation` passed!")


def test_baseline_head_scores(baseline_head_scores: Callable):
    g = t.Generator().manual_seed(0)
    n_layers, batch, pos, heads, d = 2, 3, 4, 3, 5
    names = [f"blocks.{l}.attn.hook_z" for l in range(n_layers)]
    clean = {n: t.randn(batch, pos, heads, d, generator=g) for n in names}
    corrupt = {n: t.randn(batch, pos, heads, d, generator=g) for n in names}
    grads = {n: t.randn(batch, pos, heads, d, generator=g) for n in names}
    result = baseline_head_scores(clean, grads, corrupt, n_layers, seed=0)
    expected_keys = {"activation change only", "gradient only", "AP, shuffled pairing"}
    assert set(result) == expected_keys, f"Expected keys {expected_keys}, got {set(result)}"
    for key, value in result.items():
        assert value.shape == (n_layers, heads), f"{key!r} should have shape (n_layers, n_heads), got {tuple(value.shape)}"
    delta = t.stack([corrupt[n] - clean[n] for n in names])
    grad = t.stack([grads[n] for n in names])
    t.testing.assert_close(result["activation change only"], delta.norm(dim=-1).sum((1, 2)))
    t.testing.assert_close(result["gradient only"], grad.norm(dim=-1).sum((1, 2)))
    # The shuffled pairing must pair each head's delta with exactly one head's gradient, as a permutation
    d_flat = delta.permute(1, 2, 0, 3, 4).reshape(batch, pos, n_layers * heads, d)
    g_flat = grad.permute(1, 2, 0, 3, 4).reshape(batch, pos, n_layers * heads, d)
    pairings = t.einsum("bpid,bpjd->ij", d_flat, g_flat)  # pairings[i, j] = delta_i . grad_j
    shuffled = result["AP, shuffled pairing"].flatten()
    matches = (pairings - shuffled[:, None]).abs() < 1e-4
    assert matches.any(dim=1).all(), "Each shuffled score should be delta_i . grad_j for some head j"
    partners = matches.float().argmax(dim=1)
    assert len(set(partners.tolist())) == n_layers * heads, "The shuffled pairing should be a permutation of the heads"
    assert (partners != t.arange(n_layers * heads)).any(), "The pairing should actually be shuffled"
    print("All tests in `test_baseline_head_scores` passed!")


def test_attribution_patch_resid(attribution_patch_resid: Callable):
    g = t.Generator().manual_seed(1)
    names = [f"blocks.{l}.hook_resid_pre" for l in range(3)]
    clean = {n: t.randn(2, 4, 6, generator=g) for n in names}
    corrupt = {n: t.randn(2, 4, 6, generator=g) for n in names}
    grads = {n: t.randn(2, 4, 6, generator=g) for n in names}
    result = attribution_patch_resid(clean, grads, corrupt, 3)
    assert result.shape == (3, 4), f"Expected shape (n_layers, seq) = (3, 4), got {tuple(result.shape)}"
    for l, n in enumerate(names):
        for p in range(4):
            expected = sum((corrupt[n][b, p] - clean[n][b, p]) @ grads[n][b, p] for b in range(2))
            t.testing.assert_close(result[l, p], expected)
    print("All tests in `test_attribution_patch_resid` passed!")


def test_exact_patch_resid(exact_patch_resid: Callable, model: TransformerBridge, task):
    _, corrupt_cache = model.run_with_cache(task.corrupt_tokens)
    names = [f"blocks.{l}.hook_resid_pre" for l in range(model.cfg.n_layers)]
    result = exact_patch_resid(model, task, {n: corrupt_cache[n] for n in names})
    seq = task.clean_tokens.shape[1]
    assert result.shape == (model.cfg.n_layers, seq), f"Expected shape (n_layers, seq), got {tuple(result.shape)}"
    with t.no_grad():
        clean_value = task.metric(model(task.clean_tokens), task.answers).mean()
    with contextlib.redirect_stderr(io.StringIO()):
        expected = tl_patching.get_act_patch_resid_pre(
            model, task.clean_tokens, corrupt_cache, lambda logits: task.metric(logits, task.answers).mean() - clean_value
        )
    t.testing.assert_close(result.cpu().float(), expected.cpu().float(), atol=1e-3, rtol=1e-3)
    print("All tests in `test_exact_patch_resid` passed!")


def test_metric_along_path(metric_along_path: Callable, model: TransformerBridge, task):
    hook_name, head = "blocks.9.attn.hook_z", 9
    index = np.s_[:, :, head]
    with t.no_grad():
        _, clean_cache = model.run_with_cache(task.clean_tokens, names_filter=hook_name)
        _, corrupt_cache = model.run_with_cache(task.corrupt_tokens, names_filter=hook_name)
    clean_acts, corrupt_acts = {hook_name: clean_cache[hook_name]}, {hook_name: corrupt_cache[hook_name]}
    values, slopes = metric_along_path(model, task, hook_name, index, [0.0, 0.5, 1.0], clean_acts, corrupt_acts)
    assert len(values) == 3 and len(slopes) == 3, "Expected one value and one slope per alpha"
    assert abs(values[0]) < 1e-4, f"f(0) should be 0 (the clean run), got {values[0]}"

    # f(1) should equal exact patching of this head
    def patch(z, hook):
        z[:, :, head] = corrupt_acts[hook_name][:, :, head]
        return z

    with t.no_grad():
        clean_value = task.metric(model(task.clean_tokens), task.answers).mean().item()
        patched = task.metric(model.run_with_hooks(task.clean_tokens, fwd_hooks=[(hook_name, patch)]), task.answers).mean().item()
    assert abs(values[2] - (patched - clean_value)) < 1e-3, f"f(1) = {values[2]:.4f} should equal the exact patching effect {patched - clean_value:.4f}"
    # f'(0) should equal the AP score of this head
    metric_fn = lambda logits: task.metric(logits, task.answers).mean()
    _, acts, grads = _retain_grads(model, task.clean_tokens, metric_fn, [hook_name])
    ap = ((corrupt_acts[hook_name][:, :, head] - acts[hook_name][:, :, head]) * grads[hook_name][:, :, head]).sum().item()
    assert abs(slopes[0] - ap) < 1e-3 * max(1, abs(ap)), f"f'(0) = {slopes[0]:.4f} should equal the AP score {ap:.4f}"
    # The slope at 0.5 should match a finite difference of f around 0.5
    v_lo, _ = metric_along_path(model, task, hook_name, index, [0.49], clean_acts, corrupt_acts)
    v_hi, _ = metric_along_path(model, task, hook_name, index, [0.51], clean_acts, corrupt_acts)
    fd = (v_hi[0] - v_lo[0]) / 0.02
    assert abs(slopes[1] - fd) < 0.05 * max(1, abs(fd)), f"f'(0.5) = {slopes[1]:.4f} doesn't match the finite difference {fd:.4f}"
    print("All tests in `test_metric_along_path` passed!")


def test_integrated_gradients_component(integrated_gradients_component: Callable, metric_along_path: Callable, model: TransformerBridge, task):
    hook_name = "blocks.0.hook_mlp_out"
    index = np.s_[:, 10]
    with t.no_grad():
        _, clean_cache = model.run_with_cache(task.clean_tokens, names_filter=hook_name)
        _, corrupt_cache = model.run_with_cache(task.corrupt_tokens, names_filter=hook_name)
    clean_acts, corrupt_acts = {hook_name: clean_cache[hook_name]}, {hook_name: corrupt_cache[hook_name]}
    _, slopes = metric_along_path(model, task, hook_name, index, [0.0, 0.25, 0.5, 0.75], clean_acts, corrupt_acts)
    ig1 = integrated_gradients_component(model, task, hook_name, index, 1, clean_acts, corrupt_acts)
    assert abs(ig1 - slopes[0]) < 1e-4, "With one step, integrated gradients should equal attribution patching (the slope at alpha=0)"
    ig4 = integrated_gradients_component(model, task, hook_name, index, 4, clean_acts, corrupt_acts)
    assert abs(ig4 - sum(slopes) / 4) < 1e-4, "With 4 steps, use the left Riemann sum over alpha = 0, 0.25, 0.5, 0.75"
    print("All tests in `test_integrated_gradients_component` passed!")


def test_build_edge_mask(build_edge_mask: Callable, sender_names: list[str], receiver_names: list[str]):
    mask = build_edge_mask()
    assert mask.dtype == t.bool, "The mask should be boolean"
    assert mask.shape == (len(sender_names), len(receiver_names)), f"Expected shape (senders, receivers), got {tuple(mask.shape)}"
    assert mask.sum().item() == 32491, f"Expected 32,491 edges, got {mask.sum().item():,}"
    s, r = sender_names.index, receiver_names.index
    checks = [
        ("input", "a0.0<q>", True), ("input", "logits", True), ("a0.0", "a0.1<q>", False), ("a0.0", "m0", True),
        ("m0", "a0.3<k>", False), ("m0", "a1.0<v>", True), ("a11.7", "logits", True), ("m11", "logits", True),
        ("a11.0", "m10", False), ("a5.5", "a6.9<k>", True), ("m3", "m3", False), ("a3.0", "a3.0<v>", False),
    ]
    for sender, receiver, expected in checks:
        assert mask[s(sender), r(receiver)].item() == expected, f"Edge {sender} -> {receiver} should be {'present' if expected else 'absent'}"
    print("All tests in `test_build_edge_mask` passed!")


def test_sender_activations(sender_activations: Callable, model: TransformerBridge):
    tokens, _, _ = _small_ioi(model)
    result = sender_activations(model, tokens)
    n_senders = 1 + model.cfg.n_layers * (model.cfg.n_heads + 1)
    assert result.shape == (*tokens.shape, n_senders, model.cfg.d_model), f"Expected shape (batch, pos, {n_senders}, d_model), got {tuple(result.shape)}"
    _, cache = model.run_with_cache(tokens)
    final = cache[f"blocks.{model.cfg.n_layers - 1}.hook_resid_post"]
    t.testing.assert_close(result.sum(dim=2) + model.b_O.sum(0), final, atol=1e-3, rtol=1e-3,
                           msg="Senders plus the attention output biases should add up to the final residual stream")
    t.testing.assert_close(result[:, :, 0], cache["blocks.0.hook_resid_pre"], msg="Sender 0 should be the input embeddings")
    t.testing.assert_close(result[:, :, 1 + model.cfg.n_heads], cache["blocks.0.hook_mlp_out"], msg="Sender 13 should be MLP0")
    print("All tests in `test_sender_activations` passed!")


def test_receiver_gradients(receiver_gradients: Callable, model: TransformerBridge):
    clean, corrupt, answers = _small_ioi(model)
    metric_fn = lambda logits: _ioi_metric(logits, answers).mean()
    grads = receiver_gradients(model, clean, metric_fn)
    n_receivers = model.cfg.n_layers * (3 * model.cfg.n_heads + 1) + 1
    assert grads.shape == (*clean.shape, n_receivers, model.cfg.d_model), f"Expected shape (batch, pos, {n_receivers}, d_model), got {tuple(grads.shape)}"
    final = f"blocks.{model.cfg.n_layers - 1}.hook_resid_post"
    _, _, oracle = _retain_grads(model, clean, metric_fn, ["blocks.0.hook_resid_pre", final, "blocks.4.hook_k_input", "blocks.7.hook_mlp_in"])
    t.testing.assert_close(grads[:, :, -1], oracle[final], atol=1e-5, rtol=1e-3, msg="The last receiver should be the logits (final resid_post)")
    t.testing.assert_close(grads.sum(dim=2), oracle["blocks.0.hook_resid_pre"], atol=1e-4, rtol=1e-3,
                           msg="Summed over all receivers, the gradients should equal the gradient at the input embedding")
    k_start = 4 * (3 * model.cfg.n_heads + 1) + model.cfg.n_heads
    t.testing.assert_close(grads[:, :, k_start : k_start + model.cfg.n_heads], oracle["blocks.4.hook_k_input"], atol=1e-5, rtol=1e-3,
                           msg="Layer 4's key-input gradients are in the wrong place")
    t.testing.assert_close(grads[:, :, 7 * (3 * model.cfg.n_heads + 1) + 3 * model.cfg.n_heads], oracle["blocks.7.hook_mlp_in"], atol=1e-5, rtol=1e-3,
                           msg="MLP7's input gradient is in the wrong place")
    # input_embed should replace the token embeddings
    with t.no_grad():
        corrupt_embed = model.embed(corrupt)
    swapped = receiver_gradients(model, clean, metric_fn, input_embed=corrupt_embed)
    direct = receiver_gradients(model, corrupt, metric_fn)
    t.testing.assert_close(swapped, direct, atol=1e-5, rtol=1e-3, msg="With input_embed, the model should run on those embeddings")
    print("All tests in `test_receiver_gradients` passed!")




# ---------------------------------------------------------------------------------------------------------------------
# Edge-level tests. They run your functions on a tiny hand-built transformer (2 layers, 2 heads, random weights in
# float64) whose graph has 7 senders, 15 receivers and 44 edges, small enough to check every edge against an
# independent oracle: a finite difference of the metric, a run that replaces a receiver's input with its corrupted
# value, or arithmetic done by hand on the final residual stream. While a test runs, the graph constants your functions
# read (N_LAYERS, N_HEADS, N_SENDERS, N_RECEIVERS, LOGITS_RECEIVER, EDGE_MASK) are swapped for the tiny graph's.
# ---------------------------------------------------------------------------------------------------------------------

TINY_LAYERS, TINY_HEADS = 2, 2


def _tiny_senders(n_layers: int, n_heads: int) -> list[tuple[str, int]]:
    senders = [("input", -1)]
    for layer in range(n_layers):
        senders += [("head", layer)] * n_heads + [("mlp", layer)]
    return senders


def _tiny_receivers(n_layers: int, n_heads: int) -> list[tuple[str, int, int | None]]:
    receivers = []
    for layer in range(n_layers):
        receivers += [(kind, layer, head) for kind in "qkv" for head in range(n_heads)] + [("mlp", layer, None)]
    return receivers + [("logits", n_layers - 1, None)]


def _tiny_edge_mask(n_layers: int, n_heads: int) -> t.Tensor:
    """Which sender writes before which receiver reads, from the definition in the lesson (a loop, not times)."""
    senders, receivers = _tiny_senders(n_layers, n_heads), _tiny_receivers(n_layers, n_heads)
    mask = t.zeros(len(senders), len(receivers), dtype=t.bool)
    for u, (kind_u, layer_u) in enumerate(senders):
        for v, (kind_v, layer_v, _) in enumerate(receivers):
            if kind_v == "logits" or kind_u == "input":
                mask[u, v] = True
            elif kind_v in "qkv":  # a head reads before its own layer's heads write
                mask[u, v] = layer_u < layer_v
            else:  # an MLP reads after its own layer's heads, before its own output
                mask[u, v] = layer_u < layer_v or (kind_u == "head" and layer_u == layer_v)
    return mask


def _receiver_hook(receiver: tuple[str, int, int | None], n_layers: int) -> tuple[str, int | None]:
    kind, layer, head = receiver
    if kind == "logits":
        return f"blocks.{n_layers - 1}.hook_resid_post", None
    if kind == "mlp":
        return f"blocks.{layer}.hook_mlp_in", None
    return f"blocks.{layer}.hook_{kind}_input", head


def _tiny_model() -> TransformerBridge:
    # Per-head Q/K/V input hooks require the GPT-2 bridge. Construct both the model and tokenizer offline.
    from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer

    cfg = GPT2Config(
        n_layer=TINY_LAYERS, n_embd=16, n_head=TINY_HEADS, n_inner=32, n_positions=8, vocab_size=24,
        activation_function="gelu", tie_word_embeddings=False, attn_pdrop=0.0, resid_pdrop=0.0, embd_pdrop=0.0,
    )
    with t.random.fork_rng(devices=[]):
        t.manual_seed(0)
        model = TransformerBridge.boot_transformers(
            "gpt2", hf_model=GPT2LMHeadModel(cfg).eval(), tokenizer=GPT2Tokenizer(), device="cpu", dtype=t.float64,
        )
        model.enable_compatibility_mode(no_processing=True)
    generator = t.Generator().manual_seed(0)
    with t.no_grad():
        for param in model.parameters():
            noise = t.randn(param.shape, generator=generator, dtype=t.float64)
            param.copy_((0.5 if param.ndim > 1 else 0.2) * noise)
        for block in model.blocks:
            for norm in (block.ln1, block.ln2):
                norm.w.add_(1)
        model.ln_final.w.add_(1)
    model.requires_grad_(False)
    model.set_use_split_qkv_input(True)
    model.set_use_hook_mlp_in(True)
    return model


@contextlib.contextmanager
def _tiny_graph(fn: Callable):
    """Yields (model, task, edge mask) for the tiny graph, with your function's graph constants swapped to match."""
    namespace = inspect.unwrap(fn).__globals__  # unwrap @t.no_grad(), which hides the function's own globals
    senders, receivers = _tiny_senders(TINY_LAYERS, TINY_HEADS), _tiny_receivers(TINY_LAYERS, TINY_HEADS)
    mask = _tiny_edge_mask(TINY_LAYERS, TINY_HEADS)
    tiny = dict(N_LAYERS=TINY_LAYERS, N_HEADS=TINY_HEADS, N_SENDERS=len(senders), N_RECEIVERS=len(receivers),
                LOGITS_RECEIVER=len(receivers) - 1, EDGE_MASK=mask)
    saved = {name: namespace[name] for name in tiny}
    previous_dtype = t.get_default_dtype()
    t.set_default_dtype(t.float64)
    namespace.update(tiny)
    try:
        generator = t.Generator().manual_seed(1)
        clean = t.randint(0, 24, (3, 6), generator=generator)
        corrupt = (clean + t.randint(1, 24, (3, 6), generator=generator)) % 24
        answers = t.randint(0, 24, (3, 2), generator=generator)
        task = namespace["Task"](clean, corrupt, answers, _ioi_metric)
        yield _tiny_model(), task, mask
    finally:
        namespace.update(saved)
        t.set_default_dtype(previous_dtype)


def _mean_metric(task, logits: t.Tensor) -> float:
    return task.metric(logits, task.answers).mean().item()


@t.no_grad()
def _sender_outputs(model: TransformerBridge, tokens: t.Tensor) -> t.Tensor:
    """(batch, pos, sender, d_model): input embeddings, each head's z @ W_O, each MLP's output."""
    _, cache = model.run_with_cache(tokens)
    outputs = [cache["hook_embed"] + cache["hook_pos_embed"]]
    for layer in range(model.cfg.n_layers):
        heads = t.einsum("bphd,hdm->bphm", cache[f"blocks.{layer}.attn.hook_z"], model.W_O[layer])
        outputs += list(t.unbind(heads, dim=2)) + [cache[f"blocks.{layer}.hook_mlp_out"]]
    return t.stack(outputs, dim=2)


@t.no_grad()
def _run_adding(model: TransformerBridge, tokens: t.Tensor, adds: list[tuple[int, t.Tensor]], embed: t.Tensor | None = None):
    """Logits of a run in which receiver v's input gets `amount` added (to its own head only, for a head's q/k/v)."""
    receivers = _tiny_receivers(model.cfg.n_layers, model.cfg.n_heads)
    hooks = []
    for v, amount in adds:
        name, head = _receiver_hook(receivers[v], model.cfg.n_layers)

        def add(x, hook, head=head, amount=amount):
            if head is None:
                return x + amount
            x = x.clone()
            x[:, :, head] += amount
            return x

        hooks.append((name, add))
    if embed is not None:
        hooks.insert(0, ("hook_embed", lambda x, hook: embed))
    return model.run_with_hooks(tokens, fwd_hooks=hooks)


def _edge_slopes(model: TransformerBridge, task, embed: t.Tensor | None = None, eps: float = 1e-6) -> t.Tensor:
    """For every edge: d(mean metric) / d(eps) when the receiver gets eps * (the sender's activation change)."""
    delta = _sender_outputs(model, task.corrupt_tokens) - _sender_outputs(model, task.clean_tokens)
    slopes = t.zeros(delta.shape[2], len(_tiny_receivers(model.cfg.n_layers, model.cfg.n_heads)))
    for u, v in _tiny_edge_mask(model.cfg.n_layers, model.cfg.n_heads).nonzero().tolist():
        up = _mean_metric(task, _run_adding(model, task.clean_tokens, [(v, eps * delta[:, :, u])], embed))
        down = _mean_metric(task, _run_adding(model, task.clean_tokens, [(v, -eps * delta[:, :, u])], embed))
        slopes[u, v] = (up - down) / (2 * eps)
    return slopes


@t.no_grad()
def _single_edge_effect(model: TransformerBridge, task, u: int, v: int) -> float:
    delta = _sender_outputs(model, task.corrupt_tokens) - _sender_outputs(model, task.clean_tokens)
    clean = _mean_metric(task, model(task.clean_tokens))
    return _mean_metric(task, _run_adding(model, task.clean_tokens, [(v, delta[:, :, u])])) - clean


@t.no_grad()
def _metric_with_receivers_corrupted(model: TransformerBridge, task, receivers: list[int]) -> float:
    """Mean metric when each listed receiver's whole input (every incoming edge) is its corrupted-run value."""
    _, corrupt_cache = model.run_with_cache(task.corrupt_tokens)
    all_receivers = _tiny_receivers(model.cfg.n_layers, model.cfg.n_heads)
    hooks = []
    for v in receivers:
        name, head = _receiver_hook(all_receivers[v], model.cfg.n_layers)

        def put(x, hook, name=name, head=head):
            if head is None:
                return corrupt_cache[name]
            x = x.clone()
            x[:, :, head] = corrupt_cache[name][:, :, head]
            return x

        hooks.append((name, put))
    return _mean_metric(task, model.run_with_hooks(task.clean_tokens, fwd_hooks=hooks))


@t.no_grad()
def _metric_with_edge_pair_corrupted(model: TransformerBridge, task, kind: str) -> float:
    """
    Mean metric when exactly two edges are corrupted: the input embedding -> a layer-0 receiver (the head 0 query, or
    MLP0), and that component's own output -> the logits. The sender's output in the run with the first edge corrupted
    is neither clean nor corrupted, and the second edge must replace *that* output by the corrupted one.
    """
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    receivers = _tiny_receivers(n_layers, n_heads)
    first_receiver = receivers.index(("q", 0, 0)) if kind == "head" else receivers.index(("mlp", 0, None))
    sender = 1 if kind == "head" else 1 + n_heads
    delta = _sender_outputs(model, task.corrupt_tokens) - _sender_outputs(model, task.clean_tokens)
    corrupt_output = _sender_outputs(model, task.corrupt_tokens)[:, :, sender]
    final_name = f"blocks.{n_layers - 1}.hook_resid_post"
    names = [final_name, "blocks.0.attn.hook_z", "blocks.0.hook_mlp_out"]
    name, head = _receiver_hook(receivers[first_receiver], n_layers)
    amount = delta[:, :, 0]

    def add(x, hook):
        if head is None:
            return x + amount
        x = x.clone()
        x[:, :, head] += amount
        return x

    with model.hooks(fwd_hooks=[(name, add)]):
        _, cache = model.run_with_cache(task.clean_tokens, names_filter=lambda n: n in names)
    if kind == "head":
        own_output = t.einsum("bpd,dm->bpm", cache["blocks.0.attn.hook_z"][:, :, 0], model.W_O[0][0])
    else:
        own_output = cache["blocks.0.hook_mlp_out"]
    final = cache[final_name] - own_output + corrupt_output
    return _mean_metric(task, model.unembed(model.ln_final(final)))


def test_eap_scores(eap_scores: Callable):
    with _tiny_graph(eap_scores) as (model, task, mask):
        scores = eap_scores(model, task, batch_size=len(task))
        assert scores.shape == mask.shape, f"Expected shape (senders, receivers) = {tuple(mask.shape)}, got {tuple(scores.shape)}"
        assert (scores.cpu()[~mask] == 0).all(), "Scores for non-edges should be zero (multiply by EDGE_MASK)"
        t.testing.assert_close(eap_scores(model, task, batch_size=1).cpu(), scores.cpu(), atol=1e-9, rtol=1e-9,
                               msg="Scores should not depend on the batch size (check the 1/len(task) scaling)")
        # EAP is the first-order estimate, so it is the slope of the metric as the receiver gets more of the change
        t.testing.assert_close(scores.cpu(), _edge_slopes(model, task), atol=1e-6, rtol=1e-6,
                               msg="Each score should be (activation change of the sender) . (gradient at the receiver, on the clean run)")
    print("All tests in `test_eap_scores` passed!")


def test_patch_single_edges(patch_single_edges: Callable):
    with _tiny_graph(patch_single_edges) as (model, task, mask):
        edges = [tuple(edge) for edge in mask.nonzero().tolist()]
        result = patch_single_edges(model, task, edges, batch_size=2)
        assert result.shape == (len(edges),), f"Expected one effect per edge, got shape {tuple(result.shape)}"
        expected = t.tensor([_single_edge_effect(model, task, u, v) for u, v in edges])
        t.testing.assert_close(result.cpu(), expected, atol=1e-8, rtol=1e-8,
                               msg="Each effect should be the change in the mean metric when only that edge carries the corrupted activation")
        # An oracle for the edges into the logits: add the sender's change to the final residual stream by hand
        _, cache = model.run_with_cache(task.clean_tokens)
        final = cache[f"blocks.{TINY_LAYERS - 1}.hook_resid_post"]
        delta = _sender_outputs(model, task.corrupt_tokens) - _sender_outputs(model, task.clean_tokens)
        clean_value = _mean_metric(task, model(task.clean_tokens))
        for i, (u, v) in enumerate(edges):
            if v == mask.shape[1] - 1:
                by_hand = _mean_metric(task, model.unembed(model.ln_final(final + delta[:, :, u]))) - clean_value
                assert abs(result[i].item() - by_hand) < 1e-8, f"Edge {u} -> logits: expected {by_hand:.6f}, got {result[i].item():.6f}"
        # A head's query input is only that head's: the same sender into the two heads' queries must differ
        into_heads = [i for i, (u, v) in enumerate(edges) if u == 0 and v in (0, 1)]
        assert abs(result[into_heads[0]].item() - result[into_heads[1]].item()) > 1e-6, (
            "Corrupting the input -> a0.0<q> edge and the input -> a0.1<q> edge should have different effects (patch only one head's slice)"
        )
    print("All tests in `test_patch_single_edges` passed!")


def test_run_with_circuit(run_with_circuit: Callable):
    with _tiny_graph(run_with_circuit) as (model, task, mask):
        n_layers, n_heads = TINY_LAYERS, TINY_HEADS
        clean_value = _mean_metric(task, model(task.clean_tokens))
        corrupt_value = _mean_metric(task, model(task.corrupt_tokens))
        assert abs(clean_value - corrupt_value) > 0.1, "The tiny prompts should differ in the metric"
        full = run_with_circuit(model, task, mask.clone(), batch_size=2)
        assert abs(full - clean_value) < 1e-8, f"The full graph should give the clean metric {clean_value:.6f}, got {full:.6f}"
        empty = run_with_circuit(model, task, t.zeros_like(mask), batch_size=2)
        assert abs(empty - corrupt_value) < 1e-8, f"The empty circuit should give the corrupted metric {corrupt_value:.6f}, got {empty:.6f}"
        # Removing one edge must match corrupting that edge on its own
        for u, v in mask.nonzero().tolist():
            circuit = mask.clone()
            circuit[u, v] = False
            value = run_with_circuit(model, task, circuit, batch_size=3)
            expected = clean_value + _single_edge_effect(model, task, u, v)
            assert abs(value - expected) < 1e-8, f"Removing only edge {u} -> {v}: expected {expected:.6f}, got {value:.6f}"
        # Removing every edge into some receivers gives those receivers their corrupted-run input, whatever happens upstream
        receivers = _tiny_receivers(n_layers, n_heads)
        for removed in ([receivers.index(("mlp", 0, None)), receivers.index(("q", 1, 0))], [len(receivers) - 1], [receivers.index(("v", 1, 1)), receivers.index(("mlp", 1, None))]):
            circuit = mask.clone()
            circuit[:, removed] = False
            value = run_with_circuit(model, task, circuit, batch_size=2)
            expected = _metric_with_receivers_corrupted(model, task, removed)
            assert abs(value - expected) < 1e-8, f"Without the edges into receivers {removed}: expected {expected:.6f}, got {value:.6f}"
        # A sender whose own inputs were partly corrupted passes on an output that is neither clean nor corrupted
        for kind, sender, first in [("mlp", 1 + n_heads, receivers.index(("mlp", 0, None))), ("head", 1, receivers.index(("q", 0, 0)))]:
            circuit = mask.clone()
            circuit[0, first] = False
            circuit[sender, len(receivers) - 1] = False
            value = run_with_circuit(model, task, circuit, batch_size=2)
            expected = _metric_with_edge_pair_corrupted(model, task, kind)
            assert abs(value - expected) < 1e-8, (
                f"Corrupting input -> {kind} and then {kind} -> logits: expected {expected:.6f}, got {value:.6f}. "
                "The second edge must replace the sender's output *in this run* by its corrupted output."
            )
    print("All tests in `test_run_with_circuit` passed!")


def test_faithfulness_curve(faithfulness_curve: Callable):
    with _tiny_graph(faithfulness_curve) as (model, task, mask):
        clean_value = _mean_metric(task, model(task.clean_tokens))
        corrupt_value = _mean_metric(task, model(task.corrupt_tokens))
        n_edges = int(mask.sum())
        scores = t.rand(*mask.shape, generator=t.Generator().manual_seed(0))
        result = faithfulness_curve(model, task, scores, [0, n_edges])
        assert len(result) == 2, "Expected one faithfulness value per k"
        assert abs(result[0]) < 1e-8, f"The empty circuit should have faithfulness 0, got {result[0]:.6f}"
        assert abs(result[1] - 1.0) < 1e-8, f"Keeping every edge should give faithfulness 1, got {result[1]:.6f}"
        # A circuit chosen by the scores: everything except the edges into two receivers
        receivers = _tiny_receivers(TINY_LAYERS, TINY_HEADS)
        removed = [receivers.index(("mlp", 0, None)), receivers.index(("q", 1, 0))]
        circuit = mask.clone()
        circuit[:, removed] = False
        # Signs differ so that only |score| picks the circuit: circuit edges are -1, the other edges +0.5
        chosen = t.where(circuit, t.tensor(-1.0), t.tensor(0.5))
        value = faithfulness_curve(model, task, chosen, [int(circuit.sum())])[0]
        expected = (_metric_with_receivers_corrupted(model, task, removed) - corrupt_value) / (clean_value - corrupt_value)
        assert abs(value - expected) < 1e-8, f"Expected faithfulness {expected:.6f} for that circuit, got {value:.6f}"
    print("All tests in `test_faithfulness_curve` passed!")


def test_eap_ig_scores(eap_ig_scores: Callable):
    with _tiny_graph(eap_ig_scores) as (model, task, mask):
        one_step = eap_ig_scores(model, task, n_steps=1, batch_size=len(task))
        t.testing.assert_close(one_step.cpu(), _edge_slopes(model, task), atol=1e-6, rtol=1e-6,
                               msg="With one step (alpha = 0 only), EAP-IG should equal EAP")
        # Two steps use the clean embeddings and the halfway point, and average the two gradients
        clean_embed, corrupt_embed = model.embed(task.clean_tokens), model.embed(task.corrupt_tokens)
        halfway = clean_embed + 0.5 * (corrupt_embed - clean_embed)
        expected = (_edge_slopes(model, task) + _edge_slopes(model, task, embed=halfway)) / 2
        two_steps = eap_ig_scores(model, task, n_steps=2, batch_size=2)
        t.testing.assert_close(two_steps.cpu(), expected, atol=1e-6, rtol=1e-6,
                               msg="Use alpha = k / n_steps for k = 0, ..., n_steps - 1, on the clean prompts, and average the gradients")
        # Completeness: the scores of the edges leaving the input add up to the change from clean to corrupted
        clean_value = _mean_metric(task, model(task.clean_tokens))
        corrupt_value = _mean_metric(task, model(task.corrupt_tokens))
        total = eap_ig_scores(model, task, n_steps=200, batch_size=3)[0].sum().item()
        assert abs(total - (corrupt_value - clean_value)) < 0.03 * abs(corrupt_value - clean_value), (
            f"With many steps the input's edge scores should add up to M(corrupt) - M(clean) = {corrupt_value - clean_value:+.4f}, got {total:+.4f}"
        )
    print("All tests in `test_eap_ig_scores` passed!")


def test_joint_vs_individual(joint_vs_individual: Callable):
    with _tiny_graph(joint_vs_individual) as (model, task, mask):
        receivers = _tiny_receivers(TINY_LAYERS, TINY_HEADS)
        logits = len(receivers) - 1
        clean_value = _mean_metric(task, model(task.clean_tokens))
        # One edge: joint and individual agree
        individual, joint = joint_vs_individual(model, task, [(1, logits)], batch_size=2)
        assert individual.shape == (1,), "Expected one individual effect per edge"
        assert abs(individual.item() - joint) < 1e-8, "For a single edge, the joint and individual effects should be equal"
        # Every edge into one MLP: together they give that MLP its whole corrupted input
        mlp0 = receivers.index(("mlp", 0, None))
        edges = [(u, mlp0) for u in range(mask.shape[0]) if mask[u, mlp0]]
        individual, joint = joint_vs_individual(model, task, edges, batch_size=2)
        t.testing.assert_close(individual.cpu(), t.tensor([_single_edge_effect(model, task, u, v) for u, v in edges]), atol=1e-8, rtol=1e-8)
        expected = _metric_with_receivers_corrupted(model, task, [mlp0]) - clean_value
        assert abs(joint - expected) < 1e-8, f"Corrupting every edge into MLP0 at once: expected {expected:+.6f}, got {joint:+.6f}"
        assert abs(joint - individual.sum().item()) > 1e-4, "The tiny model's edges into MLP0 should interact (joint != sum of individual effects)"
        # Two edges in a chain, where the second sender's output depends on the first edge
        edges = [(0, mlp0), (1 + TINY_HEADS, logits)]
        individual, joint = joint_vs_individual(model, task, edges, batch_size=3)
        expected = _metric_with_edge_pair_corrupted(model, task, "mlp") - clean_value
        assert abs(joint - expected) < 1e-8, f"Corrupting input -> MLP0 and MLP0 -> logits together: expected {expected:+.6f}, got {joint:+.6f}"
    print("All tests in `test_joint_vs_individual` passed!")
