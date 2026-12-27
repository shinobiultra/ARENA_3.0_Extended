"""Tests for [12.6] Multimodal SAEs, Transcoders and Crosscoders.

Each test works the answer out by hand on a small example, and checks one deliberately wrong variant where the
mistake is an easy one to make. They run in seconds on the CPU.
"""

import numpy as np
import torch as t


def _ok(name: str) -> None:
    print(f"All tests in `test_{name}` passed!")


def test_patch_masks(fn):
    # 2 photos, 3 classes, 4 patches
    cover = t.zeros(2, 3, 4)
    cover[0, 1] = t.tensor([1.0, 0.6, 0.3, 0.0])  # photo 0: class 1 covers patches 0, 1 (>= 0.5) and a bit of 2
    cover[0, 2] = t.tensor([0.0, 0.0, 0.0, 0.7])  # photo 0: class 2 covers patch 3
    cover[1, 1] = t.tensor([0.0, 0.0, 0.5, 0.0])  # exactly 0.5 counts as inside
    inside, background = fn(cover, 1)
    assert inside.dtype == t.bool and background.dtype == t.bool, "return two boolean tensors"
    assert inside.tolist() == [[True, True, False, False], [False, False, True, False]], f"inside: {inside.tolist()}"
    # Background: no class touches the patch. Patch 2 of photo 0 has 0.3 of class 1; patch 3 has class 2.
    assert background.tolist() == [[False, False, False, False], [True, True, False, True]], (
        f"background: {background.tolist()}. A patch that another object touches is not background, and neither is a "
        "patch that the concept only partly covers."
    )
    inside2, _ = fn(cover, 2)
    assert inside2.tolist() == [[False, False, False, True], [False, False, False, False]]
    _ok("patch_masks")


def test_derange(fn):
    for n in [2, 3, 10, 97]:
        for seed in range(20):
            p = fn(n, seed)
            assert sorted(p.tolist()) == list(range(n)), "a permutation of 0..n-1"
            assert (p != t.arange(n)).all(), f"n={n}, seed={seed}: index {int((p == t.arange(n)).nonzero()[0])} maps to itself"
    assert (fn(10, 0) == fn(10, 0)).all(), "the same seed must give the same permutation"
    assert not (fn(10, 0) == fn(10, 1)).all(), "different seeds should give different permutations"
    _ok("derange")


def test_topk_encode(fn):
    x = t.tensor([[1.0, 2.0], [0.0, -1.0]])
    W = t.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]])
    b_enc = t.tensor([0.0, 0.0, -0.5])
    b_dec = t.tensor([1.0, 0.0])
    # x - b_dec = [[0, 2], [-1, -1]]; pre = [[0, 2, 1.5], [-1, -1, -0.5]] (the third column adds b_enc = -0.5, and
    # the second row of W gives 2 * 1 + 0 * -1 - 0.5 = 1.5)
    z = fn(x, W, b_enc, b_dec, 2)
    assert t.allclose(z, t.tensor([[0.0, 2.0, 1.5], [0.0, 0.0, 0.0]])), f"got {z.tolist()}"
    z1 = fn(x, W, b_enc, b_dec, 1)
    assert t.allclose(z1, t.tensor([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0]])), f"k=1: {z1.tolist()}"
    assert (z >= 0).all(), "a code is never negative: keep the ReLU"
    # pre-activations [1, -3, -4.5]: the largest VALUE is feature 0, though feature 2 has the largest magnitude
    z3 = fn(t.tensor([[2.0, -3.0]]), W, b_enc, b_dec, 1)
    assert t.allclose(z3, t.tensor([[1.0, 0.0, 0.0]])), f"k=1 keeps the largest value, not the largest magnitude: got {z3.tolist()}"
    # Row 2 has no positive pre-activation at all, so its code must be all zeros even though k = 2 slots were free.
    big = t.randn(50, 16)
    code = fn(big, t.randn(16, 40), t.randn(40), t.randn(16), 5)
    assert ((code > 0).sum(-1) <= 5).all(), "at most k features are active"
    _ok("topk_encode")


def test_explained_variance(fn):
    target = t.tensor([[1.0, 0.0], [3.0, 2.0], [5.0, 4.0]])
    assert abs(fn(target, target) - 1.0) < 1e-6
    assert abs(fn(target, target.mean(0, keepdim=True).expand(3, 2))) < 1e-6, "predicting the mean explains nothing"
    pred = target.clone()
    pred[0, 0] = 2.0  # one error of 1: SSE = 1; SST = sum over columns of 8 = 16
    assert abs(fn(target, pred) - (1 - 1 / 16)) < 1e-6, (
        f"got {fn(target, pred)}; the denominator is the variance of the target around its own mean"
    )
    assert fn(target + 100, target + 100) > 0.999999, "shifting the target must not change the answer"
    _ok("explained_variance")


def test_fit_sparse(fn):
    g = t.Generator().manual_seed(0)
    n, d, f = 4096, 8, 8
    dictionary = t.nn.functional.normalize(t.randn(f, d, generator=g), dim=-1)
    which = t.randint(0, f, (n,), generator=g)
    x = dictionary[which] * (1 + t.rand(n, 1, generator=g)) + 0.01 * t.randn(n, d, generator=g)
    # An SAE: target = x
    model, losses = fn(x, x, width=16, k=1, steps=600, batch_size=512, lr=3e-3, seed=0)
    assert losses[-1] < losses[0] and losses[-1] < 0.15, f"an SAE on one-hot data should fit well, final FVU {losses[-1]:.3f}"
    # A transcoder: target is a different linear function of x, so a model that reconstructs x cannot fit it
    A = t.randn(d, 5, generator=g)
    y = x @ A
    model, losses = fn(x, y, width=16, k=1, steps=600, batch_size=512, lr=3e-3, seed=0)
    assert model["W_dec"].shape == (16, 5), "the decoder writes to the target's space"
    assert losses[-1] < 0.2, f"a transcoder must predict `target`, not rebuild x; final FVU {losses[-1]:.3f}"
    assert (model["W_dec"].norm(dim=-1) - 1).abs().max() < 1e-4, "keep every decoder row at unit norm"
    _ok("fit_sparse")


def test_modality_share(fn):
    z_img = t.tensor([[2.0, 0.0, 1.0], [2.0, 0.0, 0.0]])  # means 2, 0, 0.5
    z_txt = t.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])  # means 0, 0, 0.375
    s = fn(z_img, z_txt)
    assert abs(s[0] - 1.0) < 1e-6 and abs(s[2] - 0.5 / 0.875) < 1e-6, (
        f"got {s.tolist()}: compare each modality's MEAN activation, so a feature isn't 'image-heavy' just because "
        "there are more image positions"
    )
    assert t.isnan(s[1]), "a feature that never fires has no modality: return nan"
    _ok("modality_share")


def test_concept_score(fn):
    # 6 tokens, 3 features
    active = t.tensor([
        [1, 0, 1],
        [1, 0, 1],
        [1, 1, 0],
        [0, 1, 0],
        [0, 1, 1],
        [0, 0, 0],
    ], dtype=t.bool)
    positive = t.tensor([True, True, False, False, False, False])
    negative = t.tensor([False, False, True, True, True, False])
    s = fn(active, positive, negative)
    # feature 0: 2/2 hits, 1/3 false alarms; feature 1: 0/2, 3/3; feature 2: 2/2, 1/3
    want = t.tensor([1 - 1 / 3, 0 - 1.0, 1 - 1 / 3])
    assert t.allclose(s, want, atol=1e-6), f"got {s.tolist()}, want {want.tolist()}"
    assert s[0] > 0 > s[1], "a feature that fires more outside the concept than inside has a negative score"
    # tokens that are in neither set count for nothing: token 5 is in neither
    always = t.ones(6, 1, dtype=t.bool)
    assert float(fn(always, positive, negative)) == 0.0, "a feature that fires everywhere scores 0, not 1"
    _ok("concept_score")


def test_crossmodal_score(fn):
    img = t.tensor([[5.0, 1.0, -2.0], [0.0, 2.0, 3.0]])  # (concepts, features)
    txt = t.tensor([[0.1, 1.5, 4.0], [0.0, 1.0, 3.0]])
    s = fn(img, txt)
    assert t.allclose(s, t.tensor([[0.1, 1.0, -2.0], [0.0, 1.0, 3.0]])), (
        f"got {s.tolist()}: a feature is cross-modal for a concept only as far as its WEAKER side is selective "
        "(feature 0 is huge on images and nothing on text, so its score must stay small)"
    )
    _ok("crossmodal_score")


def test_crosscoder_encode(fn):
    x = t.tensor([[1.0, 0.0]])
    y = t.tensor([[0.0, 2.0, 1.0]])
    W_x = t.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    W_y = t.tensor([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -2.0, 0.0]])
    b = t.tensor([0.0, 0.0, 0.0, 0.0])
    # pre = x @ W_x + y @ W_y = [1, 0, 1, 0] + [2, 0, -2, 0] = [3, 0, -1, 0]
    z = fn(x, y, W_x, W_y, b, 3)
    assert t.allclose(z, t.tensor([[3.0, 0.0, 0.0, 0.0]])), f"got {z.tolist()}"
    only_x = fn(x, t.zeros_like(y), W_x, W_y, b, 2)
    assert t.allclose(only_x, t.tensor([[1.0, 0.0, 1.0, 0.0]])), f"with y = 0 the code comes from x alone, got {only_x.tolist()}"
    _ok("crosscoder_encode")


def test_crosscoder_loss(fn):
    x = t.tensor([[1.0, 2.0], [3.0, 4.0]])
    y = t.tensor([[2.0], [0.0]])
    # x_hat = 0, y_hat = y: SSE_x = 1 + 4 + 9 + 16 = 30; total variance: x: (1-2)^2+(2-3)^2 twice = 4; y: 1 + 1 = 2
    loss = fn(x, y, t.zeros_like(x), y.clone())
    assert abs(float(loss) - 30 / 6) < 1e-5, "divide the x error by the sum of both centred sums of squares"
    loss = fn(x, y, x.clone(), t.zeros_like(y))
    assert abs(float(loss) - 4 / 6) < 1e-5, "include the y error even when x is reconstructed exactly"
    assert abs(float(fn(x, y, x.clone(), y.clone()))) < 1e-8
    _ok("crosscoder_loss")


def test_relative_decoder_norm(fn):
    W_x = t.tensor([[3.0, 4.0], [0.0, 0.0], [1.0, 0.0], [3.0, 4.0]])
    W_y = t.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 0.0, 12.0]])
    r = fn(W_x, W_y)
    assert t.allclose(r, t.tensor([1.0, 0.0, 0.5, 5 / 17])), f"got {r.tolist()}; this is ||x side|| / (||x side|| + ||y side||)"
    _ok("relative_decoder_norm")


def test_feature_attribution(fn):
    z = t.tensor([[2.0, 0.0, 1.0]])  # (positions, features)
    W_dec = t.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, -2.0]])
    grad = t.tensor([[3.0, 0.5]])  # d answer / d residual at the position
    a = fn(z, grad, W_dec)
    # feature 0: 2 * (3*1 + 0.5*0) = 6; feature 1: 0; feature 2: 1 * (0.5 * -2) = -1
    assert t.allclose(a, t.tensor([[6.0, 0.0, -1.0]])), f"got {a.tolist()}"
    assert a.shape == z.shape
    _ok("feature_attribution")


def test_ablate_features(fn):
    h = t.tensor([[1.0, 2.0], [3.0, 4.0]])
    z = t.tensor([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0]])
    W_dec = t.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    out = fn(h, z, W_dec, [0, 2])
    # row 0 removes 1*[1,0] + 2*[0.5,0.5] = [2, 1]; row 1 removes 0 + 1*[0.5,0.5]
    assert t.allclose(out, t.tensor([[-1.0, 1.0], [2.5, 3.5]])), (
        f"got {out.tolist()}: subtract the chosen features' decoder contribution from h, keeping everything the "
        "SAE didn't explain (the error term)"
    )
    assert t.allclose(fn(h, z, W_dec, []), h), "ablating nothing must change nothing"
    full = fn(h, z, W_dec, [0, 1, 2])
    assert t.allclose(full, h - z @ W_dec), "ablating every feature leaves exactly the error term"
    _ok("ablate_features")


class _SpaceTokenizer:
    """A stand-in with the property that matters: a space attaches to the front of the word after it, and a space
    with nothing after it is a token of its own."""

    def encode(self, text, add_special_tokens=False):
        import re

        return [hash(tok) % 100003 for tok in re.findall(r" ?\w+|[^\w\s]| ", text)]


def test_word_position(fn):
    tok = _SpaceTokenizer()
    # "A photo of a dog." -> A, " photo", " of", " a", " dog", "." : the word is token 4
    assert fn(tok, "A photo of a {}.", "dog") == 4, f"got {fn(tok, 'A photo of a {}.', 'dog')}, want 4"
    # a word at the very start has an empty prefix
    assert fn(tok, "{} is here.", "cat") == 0, "an empty prefix has no tokens"
    # the word's token really is where the function says
    for template, word in [("Look at that {}!", "bus"), ("We talked about the {} all day.", "zebra"), ("Is there a {} here?", "kite")]:
        position = fn(tok, template, word)
        ids = tok.encode(template.format(word))
        assert ids[position] == tok.encode(" " + word)[0], (
            f"{template!r}: token {position} isn't the word. A trailing space left on the prefix is a token of its own "
            "and shifts the count by one."
        )
    _ok("word_position")
