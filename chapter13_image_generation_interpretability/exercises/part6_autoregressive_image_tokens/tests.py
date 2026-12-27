"""Tests for [13.6] Autoregressive Image Tokens.

Each test takes the learner's function. The oracles are independent where they can be: a loop over codebook rows, hand-worked
attention, torch's own scaled dot-product attention, an exact softmax for the sampler, hand-drawn images with known masks.
`solutions` is imported lazily, only for the model classes.
"""

from __future__ import annotations

import math

import torch as t
import torch.nn.functional as F


def _s():
    from . import solutions

    return solutions


def _passed(name: str) -> None:
    print(f"All tests in `{name}` passed!")


def test_nearest_codes(fn) -> None:
    gen = t.Generator().manual_seed(0)
    codebook = t.randn(7, 5, generator=gen) * t.tensor([1.0, 3.0, 0.5, 2.0, 1.0, 4.0, 0.2]).view(-1, 1)  # rows of very different length
    z = t.randn(3, 4, 5, generator=gen) * 2
    got = fn(z, codebook)
    assert got.shape == (3, 4), f"Expected shape (3, 4), got {tuple(got.shape)}"
    for i in range(3):
        for j in range(4):
            distances = [float(((z[i, j] - codebook[k]) ** 2).sum()) for k in range(7)]
            assert int(got[i, j]) == distances.index(min(distances)), f"Vector ({i}, {j}): the nearest row by squared distance is {distances.index(min(distances))}, got {int(got[i, j])}"
    assert int(fn(t.tensor([0.0, 1.0]), t.tensor([[1.0, 1.0], [-1.0, 1.0]]))) == 0, "A tie goes to the smaller index"
    assert fn(t.randn(5), codebook).shape == (), "A single vector should give a single index"
    _passed("test_nearest_codes")


def test_straight_through_quantized(fn) -> None:
    z_e = t.tensor([[1.0, 2.0], [3.0, -1.0]], requires_grad=True)
    z_q = t.tensor([[0.5, 0.0], [2.0, 2.0]], requires_grad=True)
    out = fn(z_e, z_q)
    assert t.allclose(out, z_q.detach()), "The forward value must equal z_q"
    weights = t.tensor([[1.0, 2.0], [3.0, 4.0]])
    (out * weights).sum().backward()
    assert z_e.grad is not None and t.allclose(z_e.grad, weights), "The gradient to z_e must be the incoming gradient, unchanged"
    assert z_q.grad is None or t.allclose(z_q.grad, t.zeros_like(z_q)), "No gradient should reach z_q through this branch"
    _passed("test_straight_through_quantized")


def test_vq_objective(fn) -> None:
    z_e = t.tensor([[1.0, 2.0], [0.0, -1.0]], requires_grad=True)
    z_q = t.tensor([[0.0, 0.0], [1.0, 1.0]], requires_grad=True)
    beta = 0.25
    loss = fn(z_e, z_q, beta)
    squared = (z_e.detach() - z_q.detach()).pow(2).mean()
    assert abs(float(loss) - float(squared * (1 + beta))) < 1e-6, f"Expected {float(squared * (1 + beta)):.5f}, got {float(loss):.5f}"
    loss.backward()
    diff = (z_e.detach() - z_q.detach())
    assert t.allclose(z_e.grad, beta * 2 * diff / diff.numel(), atol=1e-6), "z_e should receive only the commitment term, beta * 2 * (z_e - z_q) / N"
    assert t.allclose(z_q.grad, -2 * diff / diff.numel(), atol=1e-6), "z_q (the codebook) should receive only the codebook term, -2 * (z_e - z_q) / N"
    _passed("test_vq_objective")


def test_restart_dead_codes(fn) -> None:
    gen = t.Generator().manual_seed(1)
    codebook = t.randn(6, 3, generator=gen)
    original = codebook.clone()
    z_e = t.randn(40, 3, generator=gen) + 10
    counts = t.tensor([5, 0, 2, 0, 0, 1])
    new = fn(codebook, z_e, counts)
    assert t.equal(codebook, original), "Do not modify the input codebook in place"
    for k in (0, 2, 5):
        assert t.equal(new[k], original[k]), f"Row {k} is alive (count {int(counts[k])}) and must not change"
    for k in (1, 3, 4):
        assert any(t.equal(new[k], z) for z in z_e), f"Dead row {k} should be a copy of one of the encoder outputs"
    assert t.equal(fn(codebook, z_e, t.ones(6, dtype=t.long)), original), "With no dead codes nothing changes"
    _passed("test_restart_dead_codes")


def test_code_usage(fn) -> None:
    counts, perplexity = fn(t.tensor([[0, 0], [1, 3]]), 5)
    assert counts.tolist() == [2, 1, 0, 1, 0], f"Counts should keep the unused codes: got {counts.tolist()}"
    p = t.tensor([0.5, 0.25, 0.25])
    assert abs(perplexity - float(t.exp(-(p * p.log()).sum()))) < 1e-5, f"Perplexity should be exp(entropy) = {float(t.exp(-(p * p.log()).sum())):.4f}, got {perplexity:.4f}"
    _, uniform = fn(t.arange(8).repeat(3), 8)
    assert abs(uniform - 8) < 1e-4, "Uniform use of 8 codes has perplexity 8"
    _, collapsed = fn(t.zeros(10, dtype=t.long), 8)
    assert abs(collapsed - 1) < 1e-6, "One code used has perplexity 1"
    _passed("test_code_usage")


def test_quantization_mse(fn) -> None:
    codebook = t.tensor([[0.0, 0.0], [3.0, 1.0]])
    z_e = t.tensor([[[0.0, 1.0], [1.0, 3.0]]])  # [1, 2, 2]
    codes = t.tensor([[0, 1]])
    got = fn(z_e, codes, codebook)
    assert abs(got - (0 + 1 + 4 + 4) / 4) < 1e-6, f"Squared errors per entry are 0, 1 and 4, 4: the mean is 2.25, got {got}"
    assert abs(fn(z_e, t.tensor([[1, 0]]), codebook) - (9 + 0 + 1 + 9) / 4) < 1e-6, "The error must read the codebook rows the codes name"
    _passed("test_quantization_mse")


def test_code_gallery(fn) -> None:
    images = t.arange(2 * 3 * 4 * 6, dtype=t.float).view(2, 3, 4, 6)  # 2 images, patch size 2, a 2x3 token grid
    grids = t.tensor([[[0, 1, 0], [2, 0, 1]], [[1, 1, 2], [0, 2, 0]]])
    got = fn(grids, images, 0, 10)
    places = [(0, 0, 0), (0, 0, 2), (0, 1, 1), (1, 1, 0), (1, 1, 2)]
    assert got.shape == (5, 3, 2, 2), f"Expected 5 patches of 2x2 pixels, got shape {tuple(got.shape)}"
    for n, (i, r, c) in enumerate(places):
        assert t.equal(got[n], images[i, :, 2 * r : 2 * r + 2, 2 * c : 2 * c + 2]), f"Patch {n} should be token (image {i}, row {r}, column {c}): rows index the vertical axis"
    assert fn(grids, images, 0, 2).shape[0] == 2, "Return at most n patches"
    assert fn(grids, images, 7, 3).shape == (0, 3, 2, 2), "A code that never appears gives no patches"
    _passed("test_code_gallery")


def test_causal_attention(fn) -> None:
    gen = t.Generator().manual_seed(2)
    q, k, v = (t.randn(2, 3, 6, 4, generator=gen) for _ in range(3))
    out, weights = fn(q, k, v)
    assert out.shape == q.shape and weights.shape == (2, 3, 6, 6), "Shapes: output [..., T, d], weights [..., T, T]"
    reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert t.allclose(out, reference, atol=1e-5), "The output should match scaled dot-product attention with a causal mask"
    assert t.allclose(weights.sum(-1), t.ones(2, 3, 6), atol=1e-5), "Each query's weights must sum to 1 (mask before the softmax)"
    assert float(weights.triu(1).abs().max()) == 0.0, "Future positions must have weight exactly 0"
    v2 = v.clone()
    v2[..., 4:, :] += 5
    out2, _ = fn(q, k, v2)
    assert t.allclose(out[..., :4, :], out2[..., :4, :], atol=1e-6), "Changing later values must not change earlier outputs"
    _passed("test_causal_attention")


def test_offset_attention(fn) -> None:
    weights = t.zeros(2, 4, 4)
    for b in range(2):
        for i in range(4):
            weights[b, i, i] = 0.5  # attention to itself (offset 0) is not reported
    weights[0, 1, 0] = 0.5
    weights[0, 2, 1] = 0.25
    weights[0, 3, 0] = 0.4  # offset 3
    weights[1, 3, 1] = 0.2  # offset 2
    weights[1, 2, 0] = 0.6  # offset 2
    got = fn(weights)
    assert got.shape == (3,), f"T = 4 gives offsets 1, 2, 3: expected shape (3,), got {tuple(got.shape)}"
    expected = [(0.5 + 0.25) / (2 * 3), (0.2 + 0.6) / (2 * 2), 0.4 / (2 * 1)]  # sum of the weights at that offset / (samples * queries i >= offset)
    for o, (g, e) in enumerate(zip(got.tolist(), expected), start=1):
        assert abs(g - e) < 1e-6, f"Offset {o}: expected {e:.4f}, got {g:.4f}. Average over all samples and all T - {o} queries that have a key {o} back"
    _passed("test_offset_attention")


class _FixedModel:
    """A stand-in model: logits depend only on the length of the prefix and the class."""

    def __init__(self, vocab=5):
        self.vocab = vocab
        self.calls = []

    def __call__(self, classes, tokens, record=False):
        self.calls.append(tokens.clone())
        batch, length = tokens.shape
        logits = t.zeros(batch, length + 1, self.vocab)
        for i in range(length + 1):
            logits[:, i, (i + 1) % self.vocab] = 3.0 + i  # position i prefers token (i + 1) % vocab, harder for later positions
        logits[:, -1, 0] += classes.float() * 0  # classes do not matter here
        return logits


def test_next_token_logits(fn) -> None:
    model = _FixedModel()
    prefix = t.tensor([[2, 3], [4, 4]])
    got = fn(model, t.tensor([0, 1]), prefix)
    assert got.shape == (2, 5), f"Expected [batch, vocab], got {tuple(got.shape)}"
    assert int(got[0].argmax()) == 3 and float(got[0].max()) == 5.0, "With a 2-token prefix the model is asked about position 2 (the last output row)"
    empty = fn(model, t.tensor([0, 1]), prefix[:, :0])
    assert int(empty[0].argmax()) == 1 and float(empty[0].max()) == 3.0, "With an empty prefix the prediction comes from the class slot (position 0)"
    _passed("test_next_token_logits")


def test_pick_token(fn) -> None:
    logits = t.log(t.tensor([[0.1, 0.2, 0.3, 0.4], [0.7, 0.1, 0.1, 0.1]]))
    u = t.tensor([0.25, 0.65])
    assert fn(logits, t.tensor([0.25, 0.65]), 1.0).tolist() == [1, 0], "u = 0.25 falls in the second share (cumulative 0.1, 0.3), u = 0.65 in the first of row 2"
    assert fn(logits, t.tensor([0.0, 0.99]), 1.0).tolist() == [0, 3], "The smallest u gives the first token, a u close to 1 the last"
    # temperature: p proportional to p^(1/T); [0.1, 0.9] at T = 2 gives [0.25, 0.75]
    two = t.log(t.tensor([[0.1, 0.9]]))
    assert fn(two, t.tensor([0.2]), 2.0).tolist() == [0] and fn(two, t.tensor([0.3]), 2.0).tolist() == [1], "At temperature 2, [0.1, 0.9] becomes [0.25, 0.75]; the boundary is u = 0.25"
    counts = t.bincount(fn(t.log(t.tensor([[0.2, 0.8]])).repeat(5000, 1), t.rand(5000, generator=t.Generator().manual_seed(3)), 1.0), minlength=2)
    assert abs(counts[0] / 5000 - 0.2) < 0.03, "Uniform random numbers should give the softmax probabilities"
    _passed("test_pick_token")


def test_greedy_image_tokens(fn) -> None:
    model = _FixedModel()
    out = fn(model, t.tensor([0, 3]), 6)
    assert out.shape == (2, 6), f"Expected [batch, n_tokens], got {tuple(out.shape)}"
    assert out[0].tolist() == [1, 2, 3, 4, 0, 1], f"Each step takes the argmax of the next-token logits: expected [1, 2, 3, 4, 0, 1], got {out[0].tolist()}"
    assert any(len(c[0]) == 5 and c[0].tolist() == [1, 2, 3, 4, 0] for c in model.calls), "Feed each chosen token back as part of the next prefix"
    _passed("test_greedy_image_tokens")


class _TinyGPT:
    """A model whose next-token distribution depends on the previous token and on the class: easy to compute by hand."""

    def __call__(self, classes, tokens, record=False):
        batch, length = tokens.shape
        last = t.cat([classes[:, None], tokens], 1)  # the class stands in for "token -1"
        logits = t.zeros(batch, length + 1, 4)
        for i in range(length + 1):
            logits[t.arange(batch), i, (last[:, i] + 1) % 4] = 4.0
            logits[:, i, 3] += 0.5 * i
        return logits


def test_regenerate_with_patch(fn) -> None:
    model = _TinyGPT()
    classes = t.tensor([0, 1, 2])
    uniforms = t.rand(3, 8, generator=t.Generator().manual_seed(4))
    solutions = _s()
    original = solutions.sample(model, classes, uniforms, 1.0)
    position = t.tensor([2, 5, 0])
    code = t.tensor([3, 3, 1])
    got = fn(model, classes, original, position, code, uniforms, 1.0)
    assert got.shape == original.shape, "The output has the same shape as the input grid"
    for b in range(3):
        p = int(position[b])
        assert t.equal(got[b, :p], original[b, :p]), f"Row {b}: tokens before the edit must be kept"
        assert int(got[b, p]) == int(code[b]), f"Row {b}: the edited position must hold the forced code"
        for i in range(p + 1, 8):
            logits = model(classes[b : b + 1], got[b : b + 1, :i])[:, -1]
            expected = solutions.pick_token(logits, uniforms[b : b + 1, i], 1.0)
            assert int(got[b, i]) == int(expected), f"Row {b}, position {i}: later tokens must be regenerated from the edited prefix with uniforms[:, {i}]"
    same = fn(model, classes, original, position, original[t.arange(3), position], uniforms, 1.0)
    assert t.equal(same, original), "Editing a token to the code it already has must reproduce the original"
    assert int(fn(model, classes, original, 3, 2, uniforms, 1.0)[0, 3]) == 2, "An integer position and code are allowed"
    _passed("test_regenerate_with_patch")


def test_outside_patch_changes(fn) -> None:
    reference = t.zeros(2, 3, 6, 6)
    edited = reference.clone()
    edited[0, :, 0:2, 0:2] = 1.0  # inside the patch, all three channels
    edited[0, 1, 4, 4] = 1.0  # one pixel outside, one channel only
    edited[0, :, 5, 0] = 0.1  # below the threshold
    edited[1, :, 3, 3] = 1.0  # image 1: one pixel outside
    patch = t.zeros(6, 6, dtype=t.bool)
    patch[0:2, 0:2] = True
    got = fn(reference, edited, patch, 0.3)
    assert got.tolist() == [1, 1], f"Expected [1, 1] changed pixels outside the patch (count a pixel once, ignore changes below the threshold), got {got.tolist()}"
    assert fn(reference, edited, t.ones(6, 6, dtype=t.bool), 0.3).tolist() == [0, 0], "With the whole image as the patch, nothing is outside"
    assert fn(reference, reference, patch, 0.3).tolist() == [0, 0], "No change, no count"
    _passed("test_outside_patch_changes")


def test_object_mask_iou(fn) -> None:
    images = -t.ones(3, 3, 8, 8) * 0.8  # dark background
    red, blue = t.tensor([0.95, 0.1, 0.1]) * 2 - 1, t.tensor([0.15, 0.25, 0.95]) * 2 - 1
    truth = t.zeros(3, 8, 8, dtype=t.bool)
    truth[:, 2:6, 2:6] = True  # 16 pixels
    images[0, :, 2:6, 2:6] = red.view(3, 1, 1)  # a perfect red object
    images[1, :, 2:6, 2:4] = red.view(3, 1, 1)  # half of it (8 pixels)
    images[2, :, 2:6, 2:6] = blue.view(3, 1, 1)  # the right place, the wrong colour
    got = fn(images, truth, "red")
    assert got.shape == (3,), "One IoU per image"
    assert abs(float(got[0]) - 1.0) < 1e-6, "A perfect object has IoU 1"
    assert abs(float(got[1]) - 0.5) < 1e-6, "Half of the object: intersection 8, union 16, IoU 0.5"
    assert float(got[2]) == 0.0, "The right place in the wrong colour must score 0: the score reads colour"
    assert fn(images, truth, "blue").tolist() == [0.0, 0.0, 1.0], "Only image 3 matches the blue mask"
    extra = images.clone()
    extra[0, :, 0:2, 6:8] = red.view(3, 1, 1)  # four stray red pixels outside the truth
    assert abs(float(fn(extra, truth, "red")[0]) - 16 / 20) < 1e-6, "Stray pixels of the colour enlarge the union: IoU 16 / 20"
    empty = -t.ones(1, 3, 8, 8) * 0.8
    assert float(fn(empty, t.zeros(1, 8, 8, dtype=t.bool), "red")[0]) == 1.0, "Two empty masks count as 1"
    _passed("test_object_mask_iou")


def test_transfusion_mask(fn) -> None:
    mask = fn(3, 4)
    assert mask.shape == (7, 7) and mask.dtype == t.bool, "A [n_text + n_image, n_text + n_image] boolean mask, true where the query may attend to the key"
    for i in range(7):
        for j in range(7):
            expected = j <= i if i < 3 else True  # text queries: causal; image queries: all text and the whole image block
            assert bool(mask[i, j]) == expected, f"Query {i}, key {j}: expected {expected}"
    assert not mask[0, 3:].any(), "Text queries never see image tokens that come after them"
    assert mask[3, 6] and mask[6, 3], "Inside the image block attention is bidirectional"
    _passed("test_transfusion_mask")


def test_transfusion_loss(fn) -> None:
    got = fn(t.tensor([1.0, 3.0]), t.tensor([0.5, 0.5, 2.0]), 2.0)
    assert abs(float(got) - (2.0 + 2.0 * 1.0)) < 1e-6, f"The loss is mean text loss + lambda * mean image loss = 2 + 2 * 1 = 4, got {float(got)}"
    assert abs(float(fn(t.tensor([1.0]), t.tensor([4.0]), 0.0)) - 1.0) < 1e-6, "lambda = 0 leaves only the text loss"
    _passed("test_transfusion_loss")
