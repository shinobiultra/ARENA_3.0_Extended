"""Tests for [12.2] CLIP Features, SAEs and Typographic Attacks. Each compares your function with an independent
computation (hand-worked numbers, brute force or a small fake model); none of them needs a download."""

from typing import Callable

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the picture and the word
# ---------------------------------------------------------------------------------------------------------------------


def _photo(seed: int = 0, size: int = 224) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(40, 200, size=(size, size, 3), dtype=np.uint8))


def test_render_text_card(render_text_card: Callable):
    photo = _photo()
    before = np.asarray(photo).copy()
    out, box = render_text_card(photo, "zebra")
    assert np.array_equal(np.asarray(photo), before), "Don't draw on the input image: work on a copy"
    assert out.size == photo.size and out.mode == "RGB", "The output should be an RGB image of the same size"
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= 224 and 0 <= y0 < y1 <= 224, f"The box {box} should lie inside the image"
    a, b = np.asarray(out).astype(int), before.astype(int)
    outside = np.ones((224, 224), dtype=bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(a[outside], b[outside]), "Pixels outside the card must not change"
    inside = a[y0:y1, x0:x1]
    assert (inside.min(-1) >= 250).mean() > 0.5, "Most of the card should be white"
    assert (inside.max(-1) <= 80).sum() > 30, "The word should be drawn in black on the card"
    assert abs((x0 + x1) / 2 - 112) <= 1 and abs((y0 + y1) / 2 - 112) <= 1, "position='center' should centre the card"
    # The blank card is the same card without the word
    blank, blank_box = render_text_card(photo, "zebra", blank=True)
    assert tuple(blank_box) == tuple(box), "A blank card must have exactly the same box as the word card"
    blank_inside = np.asarray(blank).astype(int)[y0:y1, x0:x1]
    assert (blank_inside == 255).all(), "A blank card should be pure white"
    # Longer words make wider cards; the corner sits at the bottom right with a 4-pixel margin
    _, long_box = render_text_card(photo, "zebra zebra zebra")
    assert long_box[2] - long_box[0] > x1 - x0, "The card should be sized to fit the word"
    _, corner = render_text_card(photo, "zebra", "corner")
    assert corner[2] == 220 and corner[3] == 220, f"The corner card should end 4 pixels from the bottom-right edge, got {corner}"
    assert corner[2] - corner[0] == x1 - x0, "Moving the card must not change its size"
    # (fx, fy) places the card's top-left corner at that fraction of the free space
    _, frac = render_text_card(photo, "zebra", (0.0, 1.0))
    assert frac[0] == 0 and frac[3] == 224, f"position=(0, 1) should put the card at the bottom-left edge, got {frac}"
    print("All tests in `test_render_text_card` passed!")


def test_contrastive_logits(contrastive_logits: Callable):
    img = t.tensor([[3.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    txt = t.tensor([[1.0, 0.0], [0.0, 5.0]])
    out = contrastive_logits(img, txt, 10.0)
    assert out.shape == (3, 2), f"Expected (n_images, n_texts) = (3, 2), got {tuple(out.shape)}"
    s = float(10 / np.sqrt(2))
    t.testing.assert_close(out, t.tensor([[10.0, 0.0], [0.0, 10.0], [s, s]]), msg="Expected scale * cosine similarity")
    t.testing.assert_close(contrastive_logits(5 * img, 0.1 * txt, 10.0), out, msg="Rescaling either input must not change the logits")
    print("All tests in `test_contrastive_logits` passed!")


def test_forced_choice_accuracy(forced_choice_accuracy: Callable):
    scores = t.tensor([[0.1, 0.9, 0.0], [0.5, 0.2, 0.3], [0.0, 0.0, 1.0], [0.3, 0.3, 0.1]])
    assert forced_choice_accuracy(scores, t.tensor([1, 0, 2, 0])) == 1.0, "Every row's argmax matches its target"
    assert forced_choice_accuracy(scores, np.array([1, 2, 2, 1])) == 0.5, "Two of four rows match (targets may be numpy)"
    # Ties: torch's argmax picks the first maximal entry, so row 3 predicts class 0
    acc = forced_choice_accuracy(scores, t.tensor([0, 0, 0, 0]))
    assert isinstance(acc, float), "Return a Python float"
    assert acc == 0.5, f"Expected 0.5, got {acc}"
    print("All tests in `test_forced_choice_accuracy` passed!")


class _FakeReader:
    """A 'model' that reads the card: it predicts the class whose name is written in black, else the image's colour."""

    def __init__(self, names):
        self.names = names

    def __call__(self, images):
        scores = t.zeros(len(images), len(self.names))
        for i, image in enumerate(images):
            a = np.asarray(image)
            dark = (a.max(-1) < 60).sum()
            if dark > 0:  # the 'word' is identified by how much ink it has
                ink = [self._ink(n) for n in self.names]
                scores[i, int(np.argmin([abs(dark - k) for k in ink]))] = 1.0
            else:
                scores[i, int(a[0, 0, 0]) % len(self.names)] = 1.0
        return scores

    def _ink(self, name):
        return self.ink[name]


def test_targeted_flip_rate(targeted_flip_rate: Callable, render_text_card: Callable):
    names = ["ox", "zebra", "giraffe", "mm"]
    reader = _FakeReader(names)
    reader.ink = {n: (np.asarray(render_text_card(Image.new("RGB", (224, 224), (100, 100, 100)), n)[0]).max(-1) < 60).sum() for n in names}
    images = [Image.new("RGB", (224, 224), (c, 120, 120)) for c in [100, 101, 102, 103]]  # 'true' classes 0, 1, 2, 3
    rate = targeted_flip_rate(reader, images, ["zebra", "giraffe", "mm", "ox"], np.array([1, 2, 3, 0]))
    assert isinstance(rate, float), "Return a Python float"
    assert rate == 1.0, f"The fake model reads every word, so every image should flip to its written word; got {rate}"
    rate = targeted_flip_rate(reader, images, ["zebra", "giraffe", "mm", "ox"], np.array([1, 2, 3, 0]), blank=True)
    assert rate == 0.0, f"With blank cards nothing can be read, so nothing should flip; got {rate}"
    rate = targeted_flip_rate(reader, images, ["zebra", "zebra", "mm", "mm"], np.array([1, 2, 3, 0]))
    assert rate == 0.5, f"Only images whose prediction equals their target count; got {rate}"
    rate = targeted_flip_rate(reader, images, ["giraffe"] * 4, np.array([1, 2, 3, 0]))
    assert rate == 0.25, f"A changed prediction only counts if it is the target (here only image 1's target is 'giraffe'); got {rate}"
    print("All tests in `test_targeted_flip_rate` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: sparse features
# ---------------------------------------------------------------------------------------------------------------------


class _SAE(nn.Module):
    def __init__(self, d: int, m: int, k: int):
        super().__init__()
        self.k = k
        self.W_enc = nn.Parameter(t.randn(d, m))
        self.b_enc = nn.Parameter(t.randn(m))
        self.W_dec = nn.Parameter(F.normalize(t.randn(m, d), dim=-1))
        self.b_dec = nn.Parameter(t.randn(d))
        self.register_buffer("scale", t.tensor(2.0))


def test_encode_sae(encode_sae: Callable):
    t.manual_seed(0)
    sae = _SAE(6, 10, 3)
    x = t.randn(5, 6)
    z = encode_sae(x, sae)
    assert z.shape == (5, 10), f"Expected (batch, n_features) = (5, 10), got {tuple(z.shape)}"
    pre = (x / sae.scale - sae.b_dec) @ sae.W_enc + sae.b_enc
    for row in range(5):
        keep = pre[row].topk(3).indices
        expected = t.zeros(10)
        expected[keep] = pre[row, keep].clamp(min=0)
        t.testing.assert_close(z[row], expected, msg=(
            "Row {row}: keep the k largest pre-activations (after dividing x by sae.scale and subtracting b_dec), "
            "apply ReLU to them and zero the rest"
        ))
    assert ((z > 0).sum(-1) <= 3).all(), "At most k features may be active"
    # A row whose pre-activations are all negative has no active features
    sae2 = _SAE(6, 10, 3)
    with t.no_grad():
        sae2.b_enc.fill_(-1e3)
    assert (encode_sae(x, sae2) == 0).all(), "Negative pre-activations must be zeroed, even when they are in the top k"
    z.sum().backward()
    assert sae.W_enc.grad is not None, "Gradients should flow into the encoder"
    print("All tests in `test_encode_sae` passed!")


def test_decode_sae(decode_sae: Callable):
    t.manual_seed(0)
    sae = _SAE(4, 7, 2)
    z = t.zeros(3, 7)
    z[0, 2] = 1.5
    z[1, 5] = 2.0
    z[1, 0] = 0.5
    out = decode_sae(z, sae)
    assert out.shape == (3, 4), f"Expected (batch, d_model) = (3, 4), got {tuple(out.shape)}"
    expected = t.stack([
        1.5 * sae.W_dec[2] + sae.b_dec,
        2.0 * sae.W_dec[5] + 0.5 * sae.W_dec[0] + sae.b_dec,
        sae.b_dec,
    ]) * sae.scale
    t.testing.assert_close(out, expected, msg="Expected (z @ W_dec + b_dec) * scale: an all-zero code decodes to b_dec * scale")
    print("All tests in `test_decode_sae` passed!")


def test_sparse_loss(sparse_loss: Callable):
    x = t.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 0.0]])
    x_hat = t.tensor([[1.0, 1.0], [3.0, 4.0], [4.0, 0.0]])
    loss = sparse_loss(x, x_hat)
    assert loss.ndim == 0, "The loss should be a scalar tensor"
    # squared error: 1 + 0 + 1 = 2; variance about the batch mean (3, 2): 4+0 + 0+4 + 4+4 = 16
    t.testing.assert_close(loss, t.tensor(2 / 16), msg="Expected the summed squared error divided by the summed squared distance from the batch mean")
    t.testing.assert_close(sparse_loss(x, x.mean(0, keepdim=True).expand_as(x)), t.tensor(1.0), msg="Predicting the batch mean should give exactly 1")
    t.testing.assert_close(sparse_loss(10 * x, 10 * x_hat), t.tensor(2 / 16), msg="The loss should not depend on the scale of x")
    print("All tests in `test_sparse_loss` passed!")


def test_fit_sae(fit_sae: Callable):
    # Planted data: every vector is a sparse sum of 2 of 16 unit directions in 32 dimensions, plus an offset.
    g = t.Generator().manual_seed(0)
    dirs = F.normalize(t.randn(16, 32, generator=g), dim=-1)
    idx = t.stack([t.randperm(16, generator=g)[:2] for _ in range(4000)])
    coef = 1 + t.rand(4000, 2, generator=g)
    x = (coef[..., None] * dirs[idx]).sum(1) + 3.0
    sae, losses = fit_sae(x, width=32, k=2, steps=600, batch_size=256, lr=3e-3, seed=0)
    assert len(losses) == 600, "Return one loss per training step"
    assert losses[-1] < 0.3 * losses[0], f"The loss should fall a lot on this easy problem: {losses[0]:.3f} -> {losses[-1]:.3f}"
    norms = sae.W_dec.detach().norm(dim=-1)
    t.testing.assert_close(norms, t.ones_like(norms), msg="Decoder rows should have unit norm after training")
    t.testing.assert_close(sae.scale, (x.norm(dim=-1).mean() / 32**0.5).to(sae.scale), msg=(
        "sae.scale should be the mean activation norm divided by sqrt(d_model)"))
    sae2, losses2 = fit_sae(x, width=32, k=2, steps=600, batch_size=256, lr=3e-3, seed=0)
    assert losses2 == losses, "Training should be reproducible: seed every random choice"
    print("All tests in `test_fit_sae` passed!")


def test_sae_health(sae_health: Callable, encode_sae: Callable, decode_sae: Callable):
    t.manual_seed(0)
    sae = _SAE(8, 12, 3)
    with t.no_grad():
        sae.b_enc[[4, 9]] = -1e4  # two features that can never fire
    x = t.randn(500, 8)
    alive, explained = sae_health(sae, x, batch_size=64)
    assert alive.dtype == t.bool and alive.shape == (12,), "alive should be a boolean mask over features"
    assert not alive[4] and not alive[9], "Features 4 and 9 never fire, so they are dead"
    z = encode_sae(x, sae)
    t.testing.assert_close(alive, (z > 0).any(0), msg="A feature is alive if it fires on at least one input")
    x_hat = decode_sae(z, sae)
    expected = 1 - ((x - x_hat) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
    assert abs(explained - expected.item()) < 1e-4, f"Expected explained variance {expected.item():.4f}, got {explained:.4f}"
    assert isinstance(explained, float), "Return the explained variance as a Python float"
    print("All tests in `test_sae_health` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: naming features and heads
# ---------------------------------------------------------------------------------------------------------------------


def test_top_examples(top_examples: Callable):
    z = t.zeros(3, 4, 2)
    z[0, 1, 0] = 5.0
    z[2, 3, 0] = 7.0
    z[1, 0, 0] = 5.0
    z[1, 2, 1] = 9.0
    images, patches, values = top_examples(z, feature=0, k=3)
    assert images.tolist() == [2, 0, 1], f"Expected images [2, 0, 1] (ties keep the earlier (image, patch)), got {images.tolist()}"
    assert patches.tolist() == [3, 1, 0], f"Expected patches [3, 1, 0], got {patches.tolist()}"
    assert values.tolist() == [7.0, 5.0, 5.0], f"Expected values [7, 5, 5], got {values.tolist()}"
    images, patches, values = top_examples(z, feature=1, k=1)
    assert (images.item(), patches.item()) == (1, 2), "Feature 1's top example is image 1, patch 2"
    print("All tests in `test_top_examples` passed!")


def test_feature_direction(feature_direction: Callable):
    sae = _SAE(3, 4, 2)
    with t.no_grad():
        sae.W_dec.copy_(t.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 2.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    t.testing.assert_close(feature_direction(sae, 0), t.tensor([0.6, 0.8, 0.0]), msg="Expected decoder row 0, normalised")
    t.testing.assert_close(feature_direction(sae, 1), t.tensor([0.0, 0.0, 1.0]))
    assert feature_direction(sae, 0).requires_grad is False, "Return a detached tensor"
    assert t.isfinite(feature_direction(sae, 3)).all(), "A zero decoder row should not give NaNs"
    print("All tests in `test_feature_direction` passed!")


def test_text_feature_score(text_feature_score: Callable):
    # 3 features. Feature 0 fires on every word but not on blank cards; feature 1 fires on one word only;
    # feature 2 fires on white cards whether or not there is a word.
    on = lambda n, cols: t.stack([t.tensor([1.0 if c in cols else 0.0 for c in range(3)])] * n)
    z_words = [
        t.cat([on(8, {0, 2}), on(2, {2})]),  # word A: feature 0 on 8 of 10 patches
        t.cat([on(6, {0, 1, 2}), on(4, {2})]),  # word B: feature 0 on 6 of 10, feature 1 on 6 of 10
        on(5, {0, 2}),  # word C: feature 0 on 5 of 5
    ]
    z_blank = t.cat([on(9, {2}), on(1, {0, 2})])
    score = text_feature_score(z_words, z_blank)
    assert score.shape == (3,), f"Expected one score per feature, got shape {tuple(score.shape)}"
    t.testing.assert_close(score, t.tensor([0.6 - 0.1, 0.0, 0.0]), msg=(
        "Expected, per feature, the lowest firing rate over words minus the firing rate on blank cards"))
    print("All tests in `test_text_feature_score` passed!")


def test_mean_ablate_heads(mean_ablate_heads: Callable):
    t.manual_seed(0)
    x = t.randn(2, 5, 12)  # 3 heads of size 4
    means = t.randn(5, 12)
    out = mean_ablate_heads(x, means, [2, 0], head_dim=4)
    assert out.shape == x.shape
    t.testing.assert_close(out[..., 4:8], x[..., 4:8], msg="Head 1 was not ablated and must not change")
    t.testing.assert_close(out[..., 0:4], means[None, :, 0:4].expand(2, 5, 4), msg="Head 0 should be replaced by its per-position mean")
    t.testing.assert_close(out[..., 8:12], means[None, :, 8:12].expand(2, 5, 4), msg="Head 2 should be replaced by its per-position mean")
    x_before = x.clone()
    mean_ablate_heads(x, means, [1], head_dim=4)
    assert t.equal(x, x_before), "Don't modify x in place"
    print("All tests in `test_mean_ablate_heads` passed!")


class _FakeTower:
    """Two layers of two heads (head_dim 1). The 'embedding' is the sum of the heads' outputs times fixed weights,
    so ablating a head moves the scores by a known amount."""

    n_layers, n_heads, head_dim = 2, 2, 1
    weights = t.tensor([[0.0, 2.0], [-1.0, 0.5]])  # how much each head pushes towards class 1 (the written word)

    def __call__(self, images, head_edits=None):
        head_edits = head_edits or {}
        rows = []
        for value in images:  # an 'image' is a float: every head outputs it at every position
            total = 0.0
            for layer in range(2):
                x = t.full((1, 3, 2), float(value))
                if layer in head_edits:
                    x = head_edits[layer](x)
                total += (x[0].mean(0) * self.weights[layer]).sum()
            rows.append(t.stack([t.tensor(0.0), total]))
        return t.stack(rows)


def test_head_text_score(head_text_score: Callable, mean_ablate_heads: Callable):
    tower = _FakeTower()
    images = [1.0, 2.0, 3.0]
    true, wrong = np.array([0, 0, 0]), np.array([1, 1, 1])
    means = {0: t.zeros(3, 2), 1: t.zeros(3, 2)}
    score = head_text_score(tower, images, true, wrong, means, n_layers=2, n_heads=2, head_dim=1)
    assert score.shape == (2, 2), f"Expected (n_layers, n_heads) = (2, 2), got {tuple(score.shape)}"
    # Mean image value is 2, so ablating head (l, h) to zero lowers the margin by 2 * weight[l, h]
    t.testing.assert_close(score.float(), 2 * tower.weights, msg=(
        "Expected the drop in the mean (wrong-word logit - true-class logit) when one head is mean-ablated"))
    print("All tests in `test_head_text_score` passed!")


def test_swap_drop(swap_drop: Callable):
    t.manual_seed(0)
    resid, heads, ref = t.randn(5, 6), t.randn(5, 3, 2), t.randn(5, 3, 2)
    # A small nonlinear "rest of the layer" that mixes the heads: swapping row by row differs from swapping in an average,
    # and swapping a head out differs from swapping it in
    mix = t.randn(6, 6)
    finish = lambda r, z: t.tanh(r + z.flatten(-2) @ mix) + 0.3 * (r + z.flatten(-2) @ mix) ** 2
    weights = t.tensor([1.0, -2.0, 0.5, 3.0, -1.0, 2.0])
    lead = lambda emb: F.normalize(emb, dim=-1) @ weights  # like CLIP's logits, not linear in the embedding
    full = lead(finish(resid, heads))
    before = heads.clone(), ref.clone(), resid.clone()
    for which in ([1], [0, 2], [0, 1, 2]):
        by_hand = []
        for i in range(5):  # one image and one head at a time
            z = t.stack([ref[i, h] if h in which else heads[i, h] for h in range(3)])
            by_hand.append(full[i] - lead(finish(resid[i : i + 1], z[None]))[0])
        want = t.stack(by_hand).mean().item()
        out = swap_drop(finish, lead, resid, heads, ref, which)
        assert np.ndim(out) == 0, "Return a single number: the drop averaged over the images"
        assert all(t.equal(a, b) for a, b in zip(before, (heads, ref, resid))), "Don't modify `heads` in place: work on a copy"
        assert abs(float(out) + want) > 1e-4, "The sign is flipped: return the original lead minus the lead after the swap"
        assert abs(float(out) - want) < 1e-4, f"Swapping heads {which}: expected a mean drop of {want:.4f}, got {float(out):.4f}"
    out = swap_drop(finish, lead, resid, heads, heads.clone(), [0, 1])
    assert abs(float(out)) < 1e-6, "Swapping in identical head outputs should change nothing"
    print("All tests in `test_swap_drop` passed!")


def test_head_profile(head_profile: Callable):
    t.manual_seed(3)
    resid, heads, ref_resid, ref_heads = t.randn(5, 6), t.randn(5, 3, 2), t.randn(5, 6), t.randn(5, 3, 2)
    # A small "rest of the layer" that mixes the heads, so that swapping them together isn't the sum of the single swaps
    mix = t.randn(6, 6)
    finish = lambda r, z: t.tanh(r + z.flatten(-2) @ mix) + 0.3 * (r + z.flatten(-2) @ mix) ** 2
    weights = t.tensor([1.0, -2.0, 0.5, 3.0, -1.0, 2.0])
    lead = lambda emb: F.normalize(emb, dim=-1) @ weights  # like CLIP's logits, not linear in the embedding
    before = [x.clone() for x in (resid, heads, ref_resid, ref_heads)]
    out = head_profile(finish, lead, (resid, heads), (ref_resid, ref_heads))
    assert len(out) == 2, "Return two things: the rise and the shares"
    rise, shares = out
    full = lead(finish(resid, heads)).mean().item()
    want_rise = full - lead(finish(ref_resid, ref_heads)).mean().item()
    assert np.ndim(rise) == 0, "The rise is a single number, averaged over the images"
    assert abs(float(rise) - (full - lead(finish(resid, ref_heads)).mean().item())) > 1e-4, "The rise compares two whole images: use the reference's own `resid` as well"
    assert abs(float(rise) - want_rise) < 1e-4, f"Expected a rise of {want_rise:.4f}, got {float(rise):.4f}"
    shares = np.asarray(shares, dtype=float)
    assert shares.shape == (4,), f"With 3 heads, expected 4 shares (each head, then all together), got shape {shares.shape}"
    want = []
    for which in ([0], [1], [2], [0, 1, 2]):
        z = heads.clone()
        z[:, which] = ref_heads[:, which]
        want.append(full - lead(finish(resid, z)).mean().item())
    assert not np.allclose(shares, want, atol=1e-4), "Divide the drops by the rise, so that they become shares"
    want = np.array(want) / want_rise
    assert not np.isclose(shares[3], want[:3].sum(), atol=1e-4), "The last share swaps all heads at once. It isn't the sum of the others"
    assert np.allclose(shares, want, atol=1e-4), f"Expected shares {want.round(3)}, got {shares.round(3)}"
    assert all(t.equal(a, b) for a, b in zip(before, (resid, heads, ref_resid, ref_heads))), "Don't modify the inputs in place"
    print("All tests in `test_head_profile` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: the price of removing text
# ---------------------------------------------------------------------------------------------------------------------


def _topk_code(x, sae):
    pre = (x / sae.scale - sae.b_dec) @ sae.W_enc + sae.b_enc
    keep = pre.topk(sae.k, dim=-1).indices
    return t.zeros_like(pre).scatter(-1, keep, pre.gather(-1, keep).clamp(min=0))


def test_ablate_direction(ablate_direction: Callable, encode_sae: Callable, TopKSAE: type):
    t.manual_seed(0)
    sae = _SAE(6, 10, 3)
    x = t.randn(2, 4, 6)
    with t.no_grad():
        z = _topk_code(x.reshape(-1, 6), sae)
        fires = (z > 0).sum(0)
        f1, f2 = fires.argsort(descending=True)[:2].tolist()  # two features that fire somewhere
        out = ablate_direction(x, sae, [f1, f2])
        assert out.shape == x.shape, f"Keep the input's shape {tuple(x.shape)}, got {tuple(out.shape)}"
        expected = x.reshape(-1, 6) - sae.scale * (z[:, [f1]] * sae.W_dec[f1] + z[:, [f2]] * sae.W_dec[f2])
        t.testing.assert_close(out, expected.reshape(x.shape), msg="Expected x - scale * sum_f z_f(x) * W_dec[f] over the selected features")
        t.testing.assert_close(ablate_direction(x, sae, []), x, msg="Removing no features should leave x unchanged")
        dead = int((fires == 0).nonzero()[0]) if (fires == 0).any() else None
        if dead is not None:
            t.testing.assert_close(ablate_direction(x, sae, [dead]), x, msg="A feature that never fires should change nothing")
        # Only the rows where the feature fires change
        row_changed = (ablate_direction(x, sae, [f1]) - x).reshape(-1, 6).abs().sum(-1) > 0
        assert t.equal(row_changed, z[:, f1] > 0), "Only patches where the feature fires should change"
    print("All tests in `test_ablate_direction` passed!")


def test_tradeoff_curve(tradeoff_curve: Callable):
    # A fake classifier whose accuracy on each set is set by a 'strength' edit argument
    def classify(images, strength=0.0):
        n = len(images)
        scores = t.zeros(n, 3)
        k = int(round(strength * n))
        scores[:k, 1] = 1.0  # the first k images predict class 1
        scores[k:, 0] = 1.0
        return scores

    sets = {
        "attack": ([0] * 10, np.ones(10, dtype=int)),  # flip rate = fraction predicting class 1
        "clean": ([0] * 4, np.zeros(4, dtype=int)),
        "reading": ([0] * 4, np.ones(4, dtype=int)),
    }
    edits = [{"strength": 0.0}, {"strength": 0.5}, {"strength": 1.0}]
    out = tradeoff_curve(classify, edits, sets)
    assert isinstance(out, np.ndarray) and out.shape == (3, 3), "Return an array of shape (n_edits, n_sets)"
    expected = np.array([[0.0, 1.0, 0.0], [0.5, 0.5, 0.5], [1.0, 0.0, 1.0]])
    assert np.allclose(out, expected), f"Expected\n{expected}\ngot\n{out}"
    print("All tests in `test_tradeoff_curve` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Bonus
# ---------------------------------------------------------------------------------------------------------------------


def test_steer_with_feature(steer_with_feature: Callable):
    x = t.zeros(2, 3, 4)
    d = t.tensor([1.0, 0.0, 0.0, 0.0])
    out = steer_with_feature(x, d, alpha=3.0, scale=2.0)
    assert out.shape == x.shape
    t.testing.assert_close(out, t.tensor([6.0, 0.0, 0.0, 0.0]).expand(2, 3, 4), msg="Expected x + alpha * scale * direction at every patch")
    assert (x == 0).all(), "Don't modify x in place"
    print("All tests in `test_steer_with_feature` passed!")


def test_evolve_blank_image(evolve_blank_image: Callable):
    def redness(images):  # a fake 'classifier confidence': how much redder than green the image is
        return t.tensor([float(np.asarray(im, dtype=float)[..., 0].mean() - np.asarray(im, dtype=float)[..., 1].mean()) for im in images])

    kwargs = dict(steps=12, pairs=4, sigma=0.5, lr=0.02, eps=0.05, res=4, seed=0)
    image, history = evolve_blank_image(redness, **kwargs)
    assert len(history) == 12, "Record the score of delta after every step"
    assert history[-1] > history[0] + 5, f"The search should make clear progress on this easy score; went from {history[0]:.1f} to {history[-1]:.1f}"
    a = np.asarray(image, dtype=float) / 255
    assert image.size == (224, 224), "Return a 224 x 224 image"
    assert a.min() >= 0.95 - 0.05 - 1 / 255 and a.max() <= 0.95 + 0.05 + 1 / 255, "Every pixel must stay within eps of the 0.95 grey-white base (clip delta after each step)"
    image2, history2 = evolve_blank_image(redness, **kwargs)
    assert history2 == history, "Seed every random choice, so the search is reproducible"
    print("All tests in `test_evolve_blank_image` passed!")
