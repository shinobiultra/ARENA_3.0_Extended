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
    z = t.zeros(4, 4, 3)  # [images, positions, features]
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
    imgs, pos = top_patches(z, 2, 4)
    assert imgs.tolist() == [1, 0, 2], f"feature 2 never fires in image 3, so image 3 is not one of its top images, even when you ask for 4; got {imgs.tolist()}"
    assert len(pos) == 3, "the two returned tensors have the same length"
    imgs, _ = top_patches(z, 0, 4)
    assert len(imgs) == 0, f"a feature that never fires has no top images, got {imgs.tolist()}"
    _passed("test_top_patches")


def test_subject_share(subject_share):
    subject_of = t.tensor([0, 1, 1, 1, 2, 0])
    z = t.zeros(6, 3, 2)
    z[1, 0, 0], z[2, 1, 0], z[0, 2, 0], z[3, 0, 0], z[4, 0, 0] = 9.0, 8.0, 7.0, 6.0, 1.0
    subject, share = subject_share(z, 0, subject_of, n=4)
    assert (int(subject), round(float(share), 4)) == (1, 0.75), f"the 4 strongest images show subjects 1, 1, 0, 1: expected subject 1 with share 0.75, got {subject}, {share}"
    subject, share = subject_share(z, 0, subject_of, n=4, subject=0)
    assert (int(subject), round(float(share), 4)) == (0, 0.25), f"with subject=0 given, count subject 0 (1 of 4) and don't look for the most common one; got {subject}, {share}"
    one = t.zeros(6, 3, 1)
    one[2, :, 0] = t.tensor([5.0, 4.0, 3.0])  # fires at three positions of ONE image
    subject, share = subject_share(one, 0, subject_of, n=4)
    assert (int(subject), round(float(share), 4)) == (1, 0.25), (
        f"a feature that fires in a single image has 1 of the 4 images it needs, whatever the number of positions: expected share 0.25, got {share}"
    )
    _passed("test_subject_share")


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


def _run_hook(hook, x, calls=1, as_tuple=False):
    """The outputs of `calls` successive calls of a block with one hook installed."""
    block = _Block(as_tuple)
    handle = block.register_forward_hook(hook)
    with t.no_grad():
        outs = [block(x) for _ in range(calls)]
    handle.remove()
    return outs


def test_paint_hook(paint_hook):
    x = t.tensor([[[1.0, -4.0, 2.0], [0.5, 3.0, -1.0]], [[0.0, 1.0, 0.0], [2.0, 2.0, 2.0]]]) / 2  # two images, two positions; the block returns 2x
    plain = 2 * x
    direction = t.tensor([0.0, 3.0, 4.0])  # length 5, so its unit vector is (0, 0.6, 0.8)
    outs = _run_hook(paint_hook(direction, 10.0, steps={1}), x, calls=3)
    assert t.equal(outs[0], plain), "call 0 is not in `steps`: no edit"
    assert t.equal(outs[2], plain), "call 2 is not in `steps`: no edit"
    want = plain + t.tensor([0.0, 6.0, 8.0])
    assert t.allclose(outs[1], want), f"add `strength` times the UNIT vector along `direction`, here (0, 6, 8), at every position; got a change of {outs[1] - plain}"
    assert t.allclose((outs[1] - plain).norm(dim=-1), t.full((2, 2), 10.0)), "the edit's norm at a painted position is exactly `strength`"
    out = _run_hook(paint_hook(direction, 10.0, steps={0}, positions=t.tensor([False, True])), x)[0]
    assert t.equal(out[:, 0], plain[:, 0]), "position 0 is outside the mask: it must not change"
    assert t.allclose(out[:, 1], want[:, 1]), "position 1 is inside the mask, in every image of the batch"
    out = _run_hook(paint_hook(direction, 10.0, steps={0}), x, as_tuple=True)[0]
    assert isinstance(out, tuple), "keep the output's type: a tuple stays a tuple"
    assert t.allclose(out[0], want)
    half = _run_hook(paint_hook(direction, 10.0, steps={0}), x.half())[0]
    assert half.dtype == t.float16, "return the dtype the block returned"
    _passed("test_paint_hook")


def test_matched_random_direction(matched_random_direction):
    d = t.zeros(400)
    d[3] = 7.0
    r = matched_random_direction(d, seed=0)
    assert r.shape == d.shape
    assert abs(float(r.norm()) - 7.0) < 1e-3, f"the control must have the same length as the direction it controls for (7), got {float(r.norm()):.3f}"
    assert abs(float(r @ d)) < 1e-2, "remove the part of the random vector that points along the direction, so that the control contains none of the feature"
    assert t.equal(r, matched_random_direction(d, seed=0)), "the same seed gives the same control"
    assert float((matched_random_direction(d, seed=1) - r).norm()) > 1, "a different seed gives a different control"
    assert int((r.abs() > 1e-3).sum()) > 300, "a random direction in all 400 dimensions, not another axis"
    small = matched_random_direction(t.tensor([3.0, 4.0]), seed=0)
    assert abs(float(small.norm()) - 5.0) < 1e-3 and abs(float(small @ t.tensor([3.0, 4.0]))) < 1e-3, "remove the overlap first and set the length afterwards, not the other way round"
    _passed("test_matched_random_direction")


def test_inside_outside_change(inside_outside_change):
    before = t.full((2, 3, 8, 8), 0.5)
    after = before.clone()
    after[0, :, :4, :4] += 0.4  # picture 0 changes in its top-left quarter only
    after[1, :, 4:, :] -= 0.1  # picture 1 gets darker in its bottom half
    positions = t.tensor([True, False, False, False])  # a 2 x 2 grid: the top-left cell is painted
    inside, outside = inside_outside_change(before, after, positions)
    assert inside.shape == (2,) and outside.shape == (2,), "one number per picture"
    assert t.allclose(inside, t.tensor([0.4, 0.0]), atol=1e-5), f"mean |change| inside the painted cell is [0.4, 0.0], got {inside}"
    assert t.allclose(outside, t.tensor([0.0, 0.1 * 32 / 48]), atol=1e-5), f"mean |change| over the 48 pixels outside is [0, 0.0667], got {outside}"
    column = t.tensor([True, False, True, False])  # the left half: row-major order, position = row * grid + column
    inside, outside = inside_outside_change(before, after, column)
    assert t.allclose(inside, t.tensor([0.2, 0.05]), atol=1e-5), f"positions are in row-major order, so [True, False, True, False] is the left half; got {inside}"
    _passed("test_inside_outside_change")


def test_similarity_changes(similarity_changes):
    target, source = t.tensor([1.0, 0.0, 0.0]), t.tensor([0.0, 1.0, 0.0])
    before = t.tensor([[0.0, 0.6, 0.8], [0.0, 0.6, 0.8]])
    after = t.tensor([[0.0, 0.0, 1.0], [0.6, 0.0, 0.8]])  # picture 0 lost its source and gained nothing; picture 1 gained the target
    out = similarity_changes(before, after, target, source)
    assert set(out) == {"target", "source", "margin"}, f"return the three changes under the names target, source and margin, got {set(out)}"
    assert t.allclose(out["target"], t.tensor([0.0, 60.0]), atol=1e-4), f"change of 100 x cosine to the target is [0, 60], got {out['target']}"
    assert t.allclose(out["source"], t.tensor([-60.0, -60.0]), atol=1e-4), f"change of 100 x cosine to the source is [-60, -60], got {out['source']}"
    assert t.allclose(out["margin"], t.tensor([60.0, 120.0]), atol=1e-4), f"the margin is target minus source, so it changes by [60, 120], got {out['margin']}"
    _passed("test_similarity_changes")


def test_paired_interval(paired_interval):
    a = t.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    mean, low, high = paired_interval(a + 1.0, a)
    assert (round(float(mean), 4), round(float(low), 4), round(float(high), 4)) == (1.0, 1.0, 1.0), (
        "every picture gains exactly 1, so the paired interval is [1, 1]: resample the differences, not the two groups separately"
    )
    noise = t.randn(400, generator=t.Generator().manual_seed(0))
    mean, low, high = paired_interval(noise + 0.5, t.zeros(400))
    assert low < mean < high
    half = 1.96 * float(noise.std()) / 20  # the normal approximation of a 95% interval for a mean of 400
    assert abs(float(high - low) / 2 - half) < 0.25 * half, f"a 95% interval should be about +-{half:.3f} wide here, got +-{float(high - low) / 2:.3f}"
    again = paired_interval(noise + 0.5, t.zeros(400))
    assert float(again[1]) == float(low), "seed the resampling, so that the interval is reproducible"
    _passed("test_paired_interval")


def test_clamp_hook(clamp_hook):
    sae = _Toy()
    x = t.tensor([[[1.0, -4.0, 2.0], [0.5, 3.0, -1.0]]]) / 2  # the block returns [[1, -4, 2], [.5, 3, -1]]
    plain = 2 * x
    outs = _run_hook(clamp_hook(sae, [0], [10.0], steps={1}), x, calls=3)
    assert t.equal(outs[0], plain) and t.equal(outs[2], plain), "only the calls in `steps` are edited"
    want = plain.clone()
    want[..., 0] = 10.0
    assert t.allclose(outs[1], want), f"write 10 into the code of feature 0 and keep everything else; got {outs[1]}"
    out = _run_hook(clamp_hook(sae, [1], [6.0], steps={0}), x)[0]
    assert abs(float(out[0, 0, 1]) - 2.0) < 1e-5, "position 0 has -4 along feature 1, all of it error (its code is 0): writing 6 gives -4 + (6 - 0) = 2, not 6"
    # two features, two DIFFERENT values: one shared value (their mean, 15) is wrong for both
    out = _run_hook(clamp_hook(sae, [0, 1], [10.0, 20.0], steps={0}), x)[0]
    want = plain.clone()
    want[..., 0] = 10.0
    want[..., 1] = t.tensor([-4.0 + 20.0, 20.0])
    assert t.allclose(out, want), f"every feature gets its own value: 10 for feature 0 and 20 for feature 1; got {out}"
    out = _run_hook(clamp_hook(sae, [0, 2], [0.0, 0.0], steps={0}), x, as_tuple=True)[0]
    assert isinstance(out, tuple), "keep the output's type"
    want = plain.clone()
    want[..., 0] = 0.0
    want[..., 2] = t.tensor([0.0, -1.0])
    assert t.allclose(out[0], want), f"clamping features 0 and 2 off removes their codes (position 1 keeps its error, -1); got {out[0]}"
    _passed("test_clamp_hook")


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


def test_shuffled_best_correlation(shuffled_best_correlation):
    g = t.Generator().manual_seed(0)
    codes = t.randn(40, 500, generator=g)
    attribute = t.randn(40, generator=g)
    null = shuffled_best_correlation(codes, attribute, shuffles=10, seed=0)
    assert null.shape == (10,), f"one number per shuffle, got {tuple(null.shape)}"
    assert (null > 0.35).all() and (null < 0.85).all(), "the best |correlation| of 500 random features with 40 shuffled labels is large (about 0.5): take the maximum over features, of the absolute value"
    assert len(set(null.tolist())) > 1, "each shuffle is a different one"
    assert t.equal(null, shuffled_best_correlation(codes, attribute, shuffles=10, seed=0)), "seed the shuffles"
    # one rare picture: any feature that fires on a single picture matches it perfectly after some shuffle
    rare = t.zeros(8)
    rare[3] = 1.0
    null = shuffled_best_correlation(t.eye(8), rare, shuffles=5, seed=1)
    assert t.allclose(null, t.ones(5), atol=1e-5), "with one positive picture and a feature for every picture, every shuffle finds a perfect feature"
    down = -t.eye(8)
    assert t.allclose(shuffled_best_correlation(down, rare, shuffles=5, seed=1), t.ones(5), atol=1e-5), "a correlation of -1 is as strong as +1: use the absolute value"
    planted = t.arange(40.0)
    assert float(shuffled_best_correlation(planted[:, None], planted, shuffles=5, seed=0).max()) < 0.9, "shuffle the attribute, or the control finds the real feature"
    _passed("test_shuffled_best_correlation")
