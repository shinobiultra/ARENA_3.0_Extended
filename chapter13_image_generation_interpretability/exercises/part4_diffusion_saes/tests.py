"""CPU tests for [13.4]: small hand-worked cases and identities. None of them loads a diffusion model."""

import torch as t
from torch import nn


def _passed(name: str) -> None:
    print(f"All tests in `{name}` passed!")


class _Block(nn.Module):
    """Stands in for a transformer block: returns a tuple (output,), as diffusers modules sometimes do."""

    def __init__(self, as_tuple: bool = False):
        super().__init__()
        self.as_tuple = as_tuple

    def forward(self, x):
        return (x * 2,) if self.as_tuple else x * 2


def test_record_block_hook(record_block_hook):
    for as_tuple in (False, True):
        block, store = _Block(as_tuple), []
        handle = block.register_forward_hook(record_block_hook(store))
        x = t.arange(12.0).reshape(1, 3, 4)
        out = block(x)
        out_tensor = out[0] if as_tuple else out
        assert len(store) == 1, "the hook should append one tensor per call"
        assert t.equal(store[0], x * 2), "store the block's output, not its input"
        assert store[0].shape == (1, 3, 4)
        block(x + 1)
        assert len(store) == 2
        assert t.equal(out_tensor, x * 2), "a recording hook must not change the output"
        assert store[0].data_ptr() != out_tensor.data_ptr(), "store a copy of the output (`.clone()`), not the output itself"
        handle.remove()
    _passed("test_record_block_hook")


def test_sample_positions(sample_positions):
    acts = t.arange(2 * 6 * 3, dtype=t.float32).reshape(2, 6, 3)
    out = sample_positions(acts, 4, seed=0)
    assert out.shape == (8, 3), f"expected (n_images * per_image, d) = (8, 3), got {tuple(out.shape)}"
    rows = {tuple(r.tolist()) for r in acts.reshape(-1, 3)}
    assert all(tuple(r.tolist()) in rows for r in out), "every row must be one of the original position vectors"
    for i in range(2):
        picked = out[4 * i : 4 * i + 4]
        assert len({tuple(r.tolist()) for r in picked}) == 4, "positions within one image are drawn without replacement"
        assert all(r[0] in acts[i, :, 0] for r in picked), "rows 4i..4i+3 must come from image i"
    assert t.equal(sample_positions(acts, 4, seed=0), out), "the same seed must give the same rows"
    assert not t.equal(sample_positions(acts, 4, seed=1), out), "a different seed should give different rows"
    _passed("test_sample_positions")


def test_residual_preserving_patch(patch):
    """The toy of the earlier study edition: replace the part of an activation a feature explains and keep the rest."""
    decoder = t.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    x = t.tensor([[3.0, 4.0, 9.0]])
    codes = t.tensor([[1.0, 2.0]])
    edited = t.tensor([[0.0, 2.0]])
    out = patch(x, codes, edited, decoder)
    assert t.allclose(out, t.tensor([[2.0, 4.0, 9.0]])), f"expected x + (edited - codes) @ decoder = [2, 4, 9], got {out}"
    assert t.equal(patch(x, codes, codes, decoder), x), "editing nothing must give the activation back exactly"
    wrong_replace = edited @ decoder
    assert not t.allclose(out, wrong_replace), "(the residual 9 must survive)"
    _passed("test_residual_preserving_patch")


def test_topk_sae(TopKSAE):
    t.manual_seed(0)
    sae = TopKSAE(d_in=5, n_features=12, k=3)
    sae.b_dec.data = t.randn(5)  # a non-zero bias, so that a missing b_dec shows
    x = t.randn(7, 5)
    z = sae.encode(x)
    assert z.shape == (7, 12), f"codes should be [batch, n_features], got {tuple(z.shape)}"
    assert ((z != 0).sum(-1) <= 3).all(), "at most k features may be active per vector"
    assert (z >= 0).all(), "codes are non-negative (ReLU before the top-k)"
    assert ((z != 0).sum(-1) == 3).float().mean() > 0.3, "most vectors should keep their k active features"
    # the kept features are the largest pre-activations
    pre = t.relu((x - sae.b_dec) @ sae.W_enc + sae.b_enc)
    kept = pre.topk(3, dim=-1).values
    assert t.allclose(z.sum(-1), kept.sum(-1), atol=1e-5), "the codes should be the k largest ReLU pre-activations, unchanged"
    x_hat = sae.decode(z)
    assert t.allclose(x_hat, z @ sae.W_dec + sae.b_dec, atol=1e-5), "decode is codes @ W_dec + b_dec"
    assert t.allclose(sae(x)[0], x_hat, atol=1e-5)
    sae.b_enc.data.fill_(-1000.0)
    assert (sae.encode(x) == 0).all(), "a negative score is not a feature: apply the ReLU before the top-k"
    sae.b_enc.data.zero_()
    zero = sae.decode(t.zeros(2, 12))
    assert t.allclose(zero, sae.b_dec.expand(2, 5), atol=1e-6), "zero codes decode to the bias"
    _passed("test_topk_sae")


def test_sae_metrics(reconstruction_mse, explained_variance, active_features):
    x = t.tensor([[1.0, 3.0], [3.0, 1.0]])
    assert abs(float(reconstruction_mse(x, t.zeros(2, 2))) - 5.0) < 1e-6, "mean over all entries of the squared error"
    assert abs(float(reconstruction_mse(x, x))) < 1e-9
    assert abs(float(explained_variance(x, x)) - 1.0) < 1e-6
    mean_only = x.mean(0, keepdim=True).expand_as(x)
    assert abs(float(explained_variance(x, mean_only))) < 1e-6, "predicting the mean explains nothing"
    assert float(explained_variance(x, t.zeros(2, 2))) < 0, "a bad reconstruction can explain less than the mean"
    wrong = 1 - ((x - x * 0.5) ** 2).sum() / (x**2).sum()  # variance about zero instead of the mean
    assert abs(float(explained_variance(x, x * 0.5)) - float(wrong)) > 1e-3, "variance is measured around the mean of x"
    z = t.tensor([[0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]])
    live = active_features(z)
    assert int(live) == 2, f"features 1 and 3 fire at least once, got {live}"
    _passed("test_sae_metrics")


def test_top_patches(top_patches):
    z = t.zeros(3, 4, 3)  # [images, positions, features]
    z[0, 1, 2] = 5.0
    z[1, 3, 2] = 7.0
    z[1, 0, 2] = 6.5  # a second strong patch of the same image must not be listed again
    z[2, 2, 2] = 1.0
    z[0, 0, 1] = 9.0
    imgs, pos = top_patches(z, 2, 2)
    assert imgs.tolist() == [1, 0], f"the two images with the strongest code of feature 2 are 1 (7.0) and 0 (5.0), got {imgs.tolist()}"
    assert pos.tolist() == [3, 1], f"each image is listed once, with the position of its strongest code; expected [3, 1], got {pos.tolist()}"
    imgs, pos = top_patches(z, 1, 1)
    assert (imgs.tolist(), pos.tolist()) == ([0], [0])
    imgs, pos = top_patches(z, 2, 10)
    assert imgs.tolist() == [1, 0, 2], "asking for more than there are images returns all of them"
    _passed("test_top_patches")


class _Toy(nn.Module):
    """A one-layer SAE stand-in with a hand-made decoder, so the steering hook can be checked by hand."""

    def __init__(self):
        super().__init__()
        self.W_dec = nn.Parameter(t.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
        self.b_dec = nn.Parameter(t.zeros(3))

    def encode(self, x):
        return t.relu(x)  # codes = the positive part of x

    def decode(self, z):
        return z @ self.W_dec + self.b_dec


def test_steer_feature_hook(steer_feature_hook):
    sae = _Toy()
    block = _Block()
    x = t.tensor([[[1.0, -4.0, 2.0], [0.5, 3.0, -1.0]]]) / 2  # block output will be 2x: [[1,-4,2],[.5,3,-1]] ... shape [1, 2, 3]
    out_plain = block(x)
    handle = block.register_forward_hook(steer_feature_hook(sae, [0], 10.0, steps={1}))
    first = block(x)  # call 0: not an edited step
    assert t.equal(first, out_plain), "call 0 is not in `steps`: no edit"
    second = block(x)  # call 1: edited
    want = out_plain.clone()
    want[..., 0] = 10.0  # codes[0] = relu(out) is replaced by 10; the other coordinates, and the error, are kept
    assert t.allclose(second, want), f"at an edited step, write value 10 into feature 0 and keep everything else; got {second}"
    third = block(x)  # call 2: not edited again
    assert t.equal(third, out_plain)
    handle.remove()
    # the error is kept: coordinate 1 of position 0 is -4 (its code is 0), so writing value 6 gives -4 + (6 - 0) = 2, not 6
    block = _Block()
    mask = t.tensor([True, False])
    handle = block.register_forward_hook(steer_feature_hook(sae, [1], 6.0, steps={0}, positions=mask))
    out = block(x)
    want = out_plain.clone()
    want[0, 0, 1] = 2.0
    assert t.allclose(out, want), f"only position 0 should change, by value - code = 6 - 0 along feature 1; got {out}"
    handle.remove()
    # several features, and a tuple output
    block = _Block(as_tuple=True)
    handle = block.register_forward_hook(steer_feature_hook(sae, [0, 2], 0.0, steps={0}))
    out = block(x)
    assert isinstance(out, tuple), "keep the output's type"
    want = out_plain.clone()
    want[..., 0] = 0.0
    want[..., 2] = t.tensor([0.0, -1.0])
    assert t.allclose(out[0], want), f"switching features 0 and 2 off removes their codes (position 1 keeps its error -1); got {out[0]}"
    handle.remove()
    _passed("test_steer_feature_hook")


def test_reconstruct_hook(reconstruct_hook):
    sae = _Toy()
    block = _Block()
    x = t.tensor([[[1.0, -4.0, 2.0]]]) / 2
    handle = block.register_forward_hook(reconstruct_hook(sae, steps={1}))
    assert t.equal(block(x), block.forward(x)), "call 0 is not edited"
    out = block(x)
    assert t.allclose(out, t.tensor([[[1.0, 0.0, 2.0]]])), f"replace the activation by decode(encode(x)): the error (-4) is lost; got {out}"
    handle.remove()
    _passed("test_reconstruct_hook")


def test_zero_shot_probs(zero_shot_probs, expected_value):
    feats = t.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    labels = t.tensor([[1.0, 0.0], [0.0, 1.0]])
    p = zero_shot_probs(feats, labels, temperature=10.0)
    assert p.shape == (3, 2)
    assert t.allclose(p.sum(-1), t.ones(3), atol=1e-6), "probabilities sum to one"
    assert p[0, 0] > 0.99 and p[1, 1] > 0.99
    want = t.softmax(t.tensor([6.0, 8.0]), 0)
    assert t.allclose(p[2], want, atol=1e-5), f"softmax of temperature * cosine; expected {want}, got {p[2]}"
    flat = zero_shot_probs(feats, labels, temperature=1.0)
    assert flat[0, 0] < p[0, 0], "a larger temperature sharpens the probabilities"
    probs = t.tensor([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    ev = expected_value(probs, t.tensor([10.0, 20.0, 30.0]))
    assert t.allclose(ev, t.tensor([15.0, 30.0])), f"expected value per image, got {ev}"
    _passed("test_zero_shot_probs")


def test_feature_attribute_correlation(feature_attribute_correlation):
    codes = t.tensor([[1.0, 0.0, 3.0], [2.0, 0.0, 1.0], [3.0, 0.0, 2.0], [4.0, 0.0, 0.0]])
    attribute = t.tensor([1.0, 2.0, 3.0, 4.0])
    c = feature_attribute_correlation(codes, attribute)
    assert c.shape == (3,)
    assert abs(float(c[0]) - 1.0) < 1e-5, "feature 0 rises exactly with the attribute"
    assert float(c[1]) == 0.0, "a feature that never fires has correlation 0, not nan"
    want = t.corrcoef(t.stack([codes[:, 2], attribute]))[0, 1]
    assert abs(float(c[2]) - float(want)) < 1e-5, f"Pearson correlation expected {float(want):.4f}, got {float(c[2]):.4f}"
    assert t.equal(c, feature_attribute_correlation(codes * 7 + 3, attribute)) or t.allclose(c, feature_attribute_correlation(codes * 7 + 3, attribute), atol=1e-5), (
        "a correlation does not change when the codes are rescaled"
    )
    _passed("test_feature_attribute_correlation")
