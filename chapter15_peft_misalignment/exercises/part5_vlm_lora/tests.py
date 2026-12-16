"""Tests for [15.5] VLM LoRA. Each takes the learner's function and checks it against an independent oracle.

Most also run a deliberately wrong variant, which must fail: a test that cannot fail proves nothing.
"""
import numpy as np
import torch as t
import torch.nn as nn
from transformer_lens import HookedTransformer, HookedTransformerConfig


def _ok(name):
    print(f"All tests in `{name}` passed!")


def _must_fail(check, wrong, label):
    """Run `check(wrong)`; it has to raise AssertionError, otherwise the test itself is too weak."""
    try:
        check(wrong)
    except AssertionError:
        return
    raise RuntimeError(f"The test accepted a deliberately wrong variant ({label}); the test is too weak.")


def tiny_lm(seed=0):
    """A random 3-layer, 16-dimensional GPT-2-shaped HookedTransformer (CPU), for tests."""
    cfg = HookedTransformerConfig(n_layers=3, d_model=16, n_ctx=32, d_head=8, n_heads=2, d_mlp=32, d_vocab=50, act_fn="gelu", normalization_type="LN", device="cpu")
    t.manual_seed(seed)
    return HookedTransformer(cfg)


def test_render_scene(fn):
    image = fn(0, 1, .3)
    assert image.shape == (8, 8, 3)
    np.testing.assert_allclose(image[1, 1], [1., 0., 0.])
    np.testing.assert_allclose(image[1, 6], [0., 0., 1.])
    np.testing.assert_allclose(image[6, 1], [0., .3, 0.])
    assert image.min() >= 0 and image.max() <= 1
    _ok('test_render_scene')


def test_lora_update(fn):
    A = np.array([[1., -2., 3.]])
    B = np.array([[2.], [-1.]])
    np.testing.assert_allclose(fn(A, B, .5), [[1., -2., 3.], [-.5, 1., -1.5]])
    A2 = np.eye(2)
    np.testing.assert_allclose(fn(A2, np.eye(2), 1.), np.eye(2)/2)
    _ok('test_lora_update')


def test_project_tokens(fn):
    features = np.array([[[1., 2., 3.], [0., 0., 1.]]])
    P = np.array([[1., 0., 0.], [0., 1., -1.]])
    D = np.array([[0., 0., 1.], [0., 0., 0.]])
    np.testing.assert_allclose(fn(features, P, D), [[[4., -1.], [1., -1.]]])
    np.testing.assert_allclose(fn(features, P, np.zeros_like(P)), [[[1., -1.], [0., -1.]]])
    _ok('test_project_tokens')


def test_decode_answers(fn):
    tokens = np.array([[[1., 0.], [0., 2.]], [[2., 0.], [0., 3.]]])
    attention = np.array([[.25, .75], [1., 0.]])
    text = np.array([[.5, 0.], [0., 1.]])
    language = np.array([[1., 2.], [0., -1.]])
    unembed = np.array([[1., 0.], [0., 1.], [1., -1.]])
    # Independent per-example loop with literal weighted token means.
    expected = []
    for b in range(2):
        h = text[b].copy()
        for p in range(2):
            h += attention[b, p] * tokens[b, p]
        expected.append(unembed @ (language @ h))
    np.testing.assert_allclose(fn(tokens, attention, text, language, unembed), expected)
    _ok('test_decode_answers')


def test_margin_recovery(fn):
    np.testing.assert_allclose(fn(np.array([3., 4.]), np.array([-1., 0.]), np.array([1., 4.])), [.5, 1.])
    result = fn(np.array([1.]), np.array([1.]), np.array([2.]))
    assert np.isnan(result[0]), 'Zero clean/corrupt gap is undefined, not successful recovery.'
    _ok('test_margin_recovery')



def test_shift_camera(fn):
    image = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3) * 3
    swapped = fn(image)
    assert swapped.dtype == np.uint8 and swapped.shape == image.shape
    for row in range(3):
        for col in range(4):
            r, g, b = image[1, row, col]
            np.testing.assert_array_equal(swapped[1, row, col], [b, g, r], err_msg="Red and blue must trade places and green must stay.")
    np.testing.assert_array_equal(fn(swapped), image, err_msg="Swapping twice must give the original back.")
    np.testing.assert_array_equal(fn(image, mix=0.0), image)
    half = fn(np.array([[[[200, 100, 0]]]], dtype=np.uint8), mix=0.5)
    np.testing.assert_array_equal(half, [[[[100, 100, 100]]]], err_msg="mix=0.5 gives the average of each pixel and its swap.")

    def flip_columns(images, mix=1.0):
        return images[:, :, ::-1]

    def check(candidate):
        out = candidate(image)
        np.testing.assert_array_equal(out[1, 0, 0], image[1, 0, 0][[2, 1, 0]])
    _must_fail(check, flip_columns, "mirrors the image instead of swapping channels")
    _ok("test_shift_camera")


def _projector_fixture():
    from torch import nn as _nn

    class Proj(_nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _nn.Sequential(_nn.Linear(8, 6), _nn.GELU(), _nn.Linear(6, 6))

        def forward(self, x):
            return self.mlp(x)

    t.manual_seed(0)
    return Proj()


def test_add_projector_lora(fn):
    proj = _projector_fixture()
    x = t.randn(5, 8)
    before = proj(x).detach().clone()
    adapted = fn(proj, 1, 8.0)
    names = {n for n, p in adapted.named_parameters() if p.requires_grad}
    assert names and all("lora_" in n for n in names), f"Only the adapter's parameters may require grad, found {sorted(names)}."
    assert sum(p.numel() for p in adapted.parameters() if p.requires_grad) == (8 + 6) + (6 + 6), "A rank-1 adapter on each of the two linear layers has r * (d_in + d_out) parameters: 14 + 12 = 26."
    t.testing.assert_close(adapted(x), before, msg="B starts at zero, so the adapted projector must equal the original.")
    for n, p in adapted.named_parameters():
        if n.endswith("lora_B"):
            p.data.normal_()
    assert (adapted(x) - before).abs().max() > 1e-3, "With B non-zero the output has to change."
    loss = adapted(x).pow(2).sum()
    loss.backward()
    assert all(p.grad is None for n, p in adapted.named_parameters() if "lora_" not in n), "The frozen weights must not receive gradients."

    def leaves_everything_trainable(projector, r, alpha):
        out = fn(projector, r, alpha)
        out.requires_grad_(True)
        return out

    def check(candidate):
        p = candidate(_projector_fixture(), 1, 8.0)
        assert all("lora_" in n for n, q in p.named_parameters() if q.requires_grad), "frozen"
    _must_fail(check, leaves_everything_trainable, "unfreezes the projector")
    _ok("test_add_projector_lora")


def test_add_language_lora(fn):
    lm = tiny_lm()
    tokens = t.randint(0, 50, (3, 7))
    with t.no_grad():
        before = lm(tokens).clone()
    adapters = fn(lm, [0, 1], 1, 8.0)
    assert len(adapters) == 2, "One adapter per chosen layer."
    names = {n for n, p in lm.named_parameters() if p.requires_grad}
    assert names and all("lora_" in n for n in names), f"Only adapter parameters may require grad, found {sorted(names)[:4]}."
    assert sum(p.numel() for p in lm.parameters() if p.requires_grad) == 2 * 1 * (16 + 3 * 16), "Rank 1 on the fused q, k, v projection: r * (d_model + 3 * d_model) per layer."
    with t.no_grad():
        t.testing.assert_close(lm(tokens), before, msg="B starts at zero, so the language model must be unchanged.")
    for adapter in adapters:
        adapter.lora_B.data.normal_()
    with t.no_grad():
        changed = lm(tokens)
    assert (changed - before).abs().max() > 1e-3, "With B non-zero the logits must change."
    lm.zero_grad()
    lm(tokens).pow(2).sum().backward()
    assert all(p.grad is None for n, p in lm.named_parameters() if "lora_" not in n), "Frozen weights must not receive gradients."
    assert all(p.grad is not None for n, p in lm.named_parameters() if "lora_" in n), "Adapter parameters must receive gradients."

    def unfreezes_gpt2(model, layers, r, alpha):
        out = fn(model, layers, r, alpha)
        model.requires_grad_(True)
        return out

    def check(candidate):
        m = tiny_lm()
        candidate(m, [0, 1], 1, 8.0)
        assert all("lora_" in n for n, p in m.named_parameters() if p.requires_grad), "frozen"
    _must_fail(check, unfreezes_gpt2, "unfreezes GPT-2")
    _ok("test_add_language_lora")


def test_residual_shift(fn):
    t.manual_seed(0)
    base = t.randn(3, 4, 6, 5) + 3.0
    other = base.clone()
    other[:, :, 1:3] += 1.0                      # change positions 1 and 2 by a vector of ones
    out = fn(other, base, slice(1, 3))  # relative to the second argument
    expected = []
    for layer in range(3):
        values = []
        for b in range(4):
            for p in (1, 2):
                values.append(float(np.linalg.norm(np.ones(5)) / np.linalg.norm(base[layer, b, p].numpy())))
        expected.append(np.mean(values))
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5)
    assert float(np.asarray(fn(other, base, slice(3, 6))).max()) == 0.0, "Positions that did not change must give 0."
    np.testing.assert_allclose(np.asarray(fn(base, base, slice(0, 6))), np.zeros(3), atol=1e-7)

    def absolute(a, b, positions):
        return (a - b)[:, :, positions].norm(dim=-1).mean(dim=(1, 2))

    def check(candidate):
        np.testing.assert_allclose(np.asarray(candidate(other, base, slice(1, 3))), expected, rtol=1e-5)
    _must_fail(check, absolute, "forgets to divide by the base norm")
    _ok("test_residual_shift")


def test_ablate_adapter_direction(fn):
    t.manual_seed(0)
    x = t.randn(4, 5, 7)
    d = t.randn(7) * 3.0
    out = fn(x, d)
    unit = d / d.norm()
    assert out.shape == x.shape
    t.testing.assert_close(out @ unit, t.zeros(4, 5), atol=1e-5, rtol=0, msg="Nothing may be left along the direction.")
    perp = t.randn(7)
    perp = perp - (perp @ unit) * unit
    t.testing.assert_close(fn(perp[None], d), perp[None], msg="Components orthogonal to the direction must pass unchanged.")
    t.testing.assert_close(fn(out, d), out, msg="Ablating twice equals ablating once.")

    def unnormalised(a, direction):
        return a - (a @ direction)[..., None] * direction

    def check(candidate):
        o = candidate(x, d)
        t.testing.assert_close(o @ unit, t.zeros(4, 5), atol=1e-5, rtol=0)
    _must_fail(check, unnormalised, "forgets to normalise the direction")
    _ok("test_ablate_adapter_direction")


def test_patch_image_tokens(fn):
    receiver = t.zeros(2, 6, 3)
    donor = t.arange(36.0).reshape(2, 6, 3)
    original = receiver.clone()
    out = fn(receiver, donor, slice(1, 4))
    t.testing.assert_close(out[:, 1:4], donor[:, 1:4])
    assert float(out[:, :1].abs().sum() + out[:, 4:].abs().sum()) == 0.0, "Only the image positions may change."
    t.testing.assert_close(receiver, original, msg="The receiver must not be modified in place.")
    t.testing.assert_close(donor, t.arange(36.0).reshape(2, 6, 3), msg="The donor must not be modified.")

    def in_place(r, dnr, positions):
        r[:, positions] = dnr[:, positions]
        return r

    def check(candidate):
        r = t.zeros(2, 6, 3)
        candidate(r, donor, slice(1, 4))
        t.testing.assert_close(r, original, msg="in place")
    _must_fail(check, in_place, "writes into the receiver")
    _ok("test_patch_image_tokens")


def test_text_only_nll(fn):
    lm = tiny_lm()
    tokens = t.randint(1, 50, (3, 9))
    tokens[:, 0] = 0
    with t.no_grad():
        logp = lm(tokens).log_softmax(-1)
    expected = -np.mean([float(logp[b, p, tokens[b, p + 1]]) for b in range(3) for p in range(8)])
    out = fn(lm, tokens)
    np.testing.assert_allclose(float(out), expected, rtol=1e-4)

    def off_by_one(model, toks):
        with t.no_grad():
            lp = model(toks).log_softmax(-1)
        return -lp[:, 1:].gather(-1, toks[:, 1:, None]).mean().item()

    def check(candidate):
        np.testing.assert_allclose(float(candidate(lm, tokens)), expected, rtol=1e-4)
    _must_fail(check, off_by_one, "scores each token with its own position's prediction")
    _ok("test_text_only_nll")
