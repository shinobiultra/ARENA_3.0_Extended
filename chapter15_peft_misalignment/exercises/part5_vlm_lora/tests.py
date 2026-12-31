"""Tests for [15.5] VLM LoRA. Each takes the learner's function and checks it against an independent oracle.

Most also run a deliberately wrong variant, which must fail: a test that cannot fail proves nothing.
"""
import numpy as np
import torch as t
import torch.nn as nn
from transformer_lens import TransformerBridge, TransformerBridgeConfig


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
    """A random 3-layer, 16-dimensional GPT-2-shaped TransformerBridge (CPU), for tests."""
    cfg = TransformerBridgeConfig(n_layers=3, d_model=16, n_ctx=32, d_head=8, n_heads=2, d_mlp=32, d_vocab=50, act_fn="gelu", normalization_type="LN", device="cpu")
    t.manual_seed(seed)
    return TransformerBridge.boot_native(cfg)


def test_render_scene(fn):
    for left, right, bg in [(0, 1, 0.3), (1, 0, 0.75), (0, 0, 0.0), (1, 1, 0.5)]:
        image = fn(left, right, bg)
        assert image.shape == (8, 8, 3) and image.dtype == np.float64, "Use a float64 (8, 8, 3) RGB array."
        for y in range(8):
            for x in range(8):
                colour = left if x < 4 else right
                expected = ([1, 0, 0] if colour == 0 else [0, 0, 1]) if y < 4 else [0, bg, 0]
                np.testing.assert_allclose(image[y, x], expected, err_msg=f"Check the pixel at row {y}, column {x}.")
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
    corrupt = np.array([1., 0.])
    gaps = np.array([2.0**-18, 2.0**-30])  # Both changes and their midpoints are exact in float32.
    np.testing.assert_allclose(
        fn(corrupt + gaps, corrupt, corrupt + gaps / 2), [.5, .5],
        err_msg="Only an exactly zero gap is undefined. A tiny change can still have a measurable recovery.",
    )
    # Overshoot, wrong-way movement and a negative gap all matter in the blank-image experiment.
    np.testing.assert_allclose(
        fn(np.array([2., 2., 1.]), np.array([0., 0., 2.]), np.array([3., -1., 0.])),
        [1.5, -0.5, 2.],
        err_msg="Use signed gaps. Don't clip the ratio or take an absolute value.",
    )
    _ok('test_margin_recovery')



def test_shift_camera(fn):
    image = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3) * 3
    original = image.copy()
    swapped = fn(image)
    np.testing.assert_array_equal(image, original, err_msg="Keep the original RGB scenes for the other camera.")
    assert swapped.dtype == np.uint8 and swapped.shape == image.shape
    assert min(swapped.strides) >= 0, "A reversed view has a negative stride. Copy it so torch.as_tensor can read it."
    for row in range(3):
        for col in range(4):
            r, g, b = image[1, row, col]
            np.testing.assert_array_equal(swapped[1, row, col], [b, g, r], err_msg="Red and blue must trade places and green must stay.")
    np.testing.assert_array_equal(fn(swapped), image, err_msg="Swapping twice must give the original back.")
    np.testing.assert_array_equal(fn(image, mix=0.0), image)
    half = fn(np.array([[[[200, 100, 0]]]], dtype=np.uint8), mix=0.5)
    np.testing.assert_array_equal(half, [[[[100, 100, 100]]]], err_msg="mix=0.5 gives the average of each pixel and its swap.")

    bright = np.array([[[[215, 40, 40], [254, 160, 251]]]], dtype=np.uint8)
    source = bright.copy()
    blended = fn(source, mix=0.5)
    assert blended.dtype == np.uint8 and min(blended.strides) >= 0, "The blended image must work with torch.as_tensor too."
    np.testing.assert_array_equal(
        blended, [[[[128, 40, 128], [252, 160, 252]]]],
        err_msg="Average channels in floating point and round ties to even before converting to uint8.",
    )
    np.testing.assert_array_equal(source, bright, err_msg="Blending must leave the original image unchanged.")
    np.testing.assert_array_equal(
        fn(bright.copy(), mix=0.25), [[[[171, 40, 84], [253, 160, 252]]]],
        err_msg="Give the swapped pixel weight mix and the original pixel weight 1 - mix.",
    )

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
            self.gain = _nn.Parameter(t.ones(()))  # A parameter outside the two wrapped layers must freeze too.

        def forward(self, x):
            return self.gain * self.mlp(x)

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

    wider = fn(_projector_fixture(), 4, 3.0)
    for i, width in [(0, 8), (2, 6)]:
        layer = wider.mlp[i]
        assert hasattr(layer, "lora_A") and hasattr(layer, "lora_B"), f"Install an adapter on projector.mlp[{i}]."
        assert layer.lora_A.shape == (4, width) and layer.lora_B.shape == (6, 4), "Use r on both layers, including for rank 4."
        assert layer.alpha == 3.0, "Pass through alpha. LoRALinear applies the rank scaling itself."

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
    assert isinstance(adapters, nn.ModuleList) and adapters is getattr(lm, "lora", None), (
        "Return the nn.ModuleList you registered as model.lora."
    )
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

    other = tiny_lm()
    chosen = fn(other, [2], 2, 3.0)
    assert len(chosen) == 1 and chosen[0].lora_A.shape == (2, 16), "Respect both the rank and the layer list."
    assert chosen[0].alpha == 3.0, "Pass alpha through to AttnLoRA."
    # The update should first appear inside block 2, even though it's first in the supplied list.
    with t.no_grad():
        early = other(tokens, stop_at_layer=2)
        original = other(tokens)
        chosen[0].lora_B.normal_()
        t.testing.assert_close(other(tokens, stop_at_layer=2), early, msg="Layer list [2] must leave blocks 0 and 1 unchanged.")
        assert (other(tokens) - original).abs().max() > 1e-3, "The selected layer's adapter must affect the logits."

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
    other[:, :, 1:3] += t.tensor([[3., 0., -4., 0., 0.], [0., 2., 0., -1., -2.]])
    out = fn(other, base, slice(1, 3))  # relative to the second argument
    expected = []
    for layer in range(3):
        values = []
        for b in range(4):
            for p, change_norm in [(1, 5.), (2, 3.)]:
                values.append(float(change_norm / np.linalg.norm(base[layer, b, p].numpy())))
        expected.append(np.mean(values))
    np.testing.assert_allclose(
        np.asarray(out), expected, rtol=1e-5,
        err_msg="Use the Euclidean length of each change. Divide by the base length before averaging.",
    )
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
    x0, d0 = x.clone(), d.clone()
    out = fn(x, d)
    t.testing.assert_close(x, x0, msg="Leave the original activations unchanged.")
    t.testing.assert_close(d, d0, msg="Normalising the input direction in place could overwrite an adapter parameter.")
    unit = d / d.norm()
    assert out.shape == x.shape
    t.testing.assert_close(out @ unit, t.zeros(4, 5), atol=1e-5, rtol=0, msg="Nothing may be left along the direction.")
    perp = t.randn(7)
    perp = perp - (perp @ unit) * unit
    t.testing.assert_close(fn(perp[None], d), perp[None], msg="Components orthogonal to the direction must pass unchanged.")
    t.testing.assert_close(
        fn(t.tensor([[3., 4., 5.]]), t.tensor([2., 0., 0.])), t.tensor([[0., 4., 5.]]),
        msg="Removing the first coordinate must preserve the other coordinates of the same vector.",
    )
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

    nonzero = t.full_like(receiver, -2.)
    expected = nonzero.clone()
    expected[:, 4:] = donor[:, 4:]
    t.testing.assert_close(
        fn(nonzero, donor, slice(4, None)), expected,
        msg="Use the supplied slice, including for a question patch. Preserve the receiver outside it.",
    )
    expected = nonzero.clone()
    expected[:, [1, 3, 5]] = donor[:, [1, 3, 5]]
    t.testing.assert_close(
        fn(nonzero, donor, slice(1, 6, 2)), expected,
        msg="Respect the step of the slice. Here only positions 1, 3 and 5 should change.",
    )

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
    tokens[:, 0] = 49  # BOS
    tokens[0, 1] = 0  # An ordinary vocabulary entry, with no padding to ignore.
    with t.no_grad():
        logp = lm(tokens).log_softmax(-1)
    expected = -np.mean([float(logp[b, p, tokens[b, p + 1]]) for b in range(3) for p in range(8)])
    out = fn(lm, tokens)
    np.testing.assert_allclose(
        float(out), expected, rtol=1e-4,
        err_msg="Average over all predicted tokens, including token ID 0. Position zero predicts the first token after BOS.",
    )

    def off_by_one(model, toks):
        with t.no_grad():
            lp = model(toks).log_softmax(-1)
        return -lp[:, 1:].gather(-1, toks[:, 1:, None]).mean().item()

    def check(candidate):
        np.testing.assert_allclose(float(candidate(lm, tokens)), expected, rtol=1e-4)
    _must_fail(check, off_by_one, "scores each token with its own position's prediction")
    _ok("test_text_only_nll")


def test_compare_patches(fn):
    """Three distinct interventions, including ties and zero-gap questions."""
    base, blank = t.ones(2, 4, 7, 3), t.zeros(2, 4, 7, 3)
    image, question = slice(1, 4), slice(4, 7)
    clean = np.array([3., 1., 2., -2.])
    corrupt = np.array([-1., 2., 2., -4.])

    # The nonzero reference gaps are 4, -1 and 2. Question 3 still counts towards the win rate.
    def run(clean, corrupt):
        calls = []

        def measure(donor, positions):
            span = list(range(7))[positions]
            if t.equal(donor, base) and span == [1, 2, 3]:
                calls.append("image <- base")
                return np.array([1., 0., 1., -4.])  # ratios 1/2, 2, undefined, 0
            if t.equal(donor, blank) and span == [1, 2, 3]:
                calls.append("image <- blank")
                return np.array([-3., 3., -1., 0.])  # ratios -1/2, -1, undefined, 2
            if t.equal(donor, base) and span == [4, 5, 6]:
                calls.append("question <- base")
                return np.array([3., 1., 1., -2.])  # ratios 1, 1, undefined, 1
            raise AssertionError("Check both the donor and positions. The blank donor should supply image tokens only.")

        out = fn(measure, base, blank, image, question, clean.copy(), corrupt.copy())
        assert isinstance(out, dict) and set(out) == {"image <- base", "image <- blank", "question <- base"}, (
            "Return one (mean recovery, win rate) pair under each of the three named keys."
        )
        assert sorted(calls) == sorted(out), "Run all three conditions exactly once. Reuse each margin vector for both metrics."
        return out

    expected = {"image <- base": (5 / 6, 0.5), "image <- blank": (1 / 6, 0.25), "question <- base": (1., 0.75)}
    results = run(clean, corrupt)
    undefined = run(corrupt, corrupt)
    for label, (recovery, wins) in expected.items():
        np.testing.assert_allclose(
            results[label], [recovery, wins], rtol=1e-5,
            err_msg=f"{label}: average defined ratios, then count strictly positive margins over ALL questions.",
        )
        np.testing.assert_allclose(
            undefined[label], [np.nan, wins], equal_nan=True,
            err_msg=f"{label}: with no defined recoveries, the win rate is still measured.",
        )
    _ok("test_compare_patches")
