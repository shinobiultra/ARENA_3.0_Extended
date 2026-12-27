"""CPU tests for [13.4]: small hand-worked cases and identities. None of them loads a diffusion model."""

import torch as t
from torch import nn


def _passed(name: str) -> None:
    print(f"All tests in `{name}` passed!")


class _Block(nn.Module):
    """Stands in for a transformer block: returns the output, or a tuple (output, something else), as diffusers modules sometimes do."""

    def __init__(self, as_tuple: bool = False):
        super().__init__()
        self.as_tuple = as_tuple

    def forward(self, x):
        return (x * 2, "extra") if self.as_tuple else x * 2


def test_record_block_hook(record_block_hook):
    for as_tuple in (False, True):
        block, store = _Block(as_tuple), []
        handle = block.register_forward_hook(record_block_hook(store))
        x = t.arange(24.0).reshape(2, 3, 4).requires_grad_()
        out = block(x)
        out_tensor = out[0] if as_tuple else out
        assert len(store) == 1, "the hook should append one tensor per call"
        assert store[0].shape == (2, 3, 4), f"store the whole batch, [2, 3, 4] here, got {tuple(store[0].shape)}"
        assert t.equal(store[0], x * 2), "store the block's output, not its input"
        assert not store[0].requires_grad, "store a detached tensor, or every recording keeps its whole computation graph in memory"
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
    many = sample_positions(t.arange(50.0).expand(20, 50)[..., None], 5, seed=0).reshape(20, 5)
    assert len({tuple(sorted(r.tolist())) for r in many}) > 10, "draw new positions for every image, not one set of positions for all of them"
    _passed("test_sample_positions")


def test_residual_preserving_patch(patch):
    """A toy: replace the part of an activation a feature explains and keep the rest."""
    decoder = t.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    x = t.tensor([[3.0, 4.0, 9.0]])
    codes = t.tensor([[1.0, 2.0]])
    edited = t.tensor([[0.0, 2.0]])
    out = patch(x, codes, edited, decoder)
    assert t.allclose(out, t.tensor([[2.0, 4.0, 9.0]])), f"expected x + (edited - codes) @ decoder = [2, 4, 9], got {out}"
    assert t.equal(patch(x, codes, codes, decoder), x), "editing nothing must give the activation back exactly"
    # two vectors, two features changed at once, and decoder rows that aren't unit vectors
    decoder = t.tensor([[2.0, 0.0, 1.0], [0.0, 3.0, 0.0]])
    x = t.tensor([[3.0, 4.0, 9.0], [1.0, 1.0, 1.0]])
    codes, edited = t.tensor([[1.0, 2.0], [0.0, 1.0]]), t.tensor([[2.0, 0.0], [0.0, 2.0]])
    want = t.tensor([[5.0, -2.0, 10.0], [1.0, 4.0, 1.0]])
    out = patch(x, codes, edited, decoder)
    assert t.allclose(out, want), f"every vector gets its own edit, summed over all features whose code changed, along the decoder rows as they are; expected {want.tolist()}, got {out.tolist()}"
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
    assert t.allclose(z, t.where(z > 0, pre, t.zeros_like(pre)), atol=1e-5), "each kept value stays in the column of its own feature"
    maps = sae.encode(x[:6].reshape(2, 3, 5))
    assert t.allclose(maps, z[:6].reshape(2, 3, 12), atol=1e-5), "encode must also work on [pictures, positions, d_in]: the top k are taken over the features, the last axis"
    x_hat = sae.decode(z)
    assert t.allclose(x_hat, z @ sae.W_dec + sae.b_dec, atol=1e-5), "decode is codes @ W_dec + b_dec"
    assert t.allclose(sae(x)[0], x_hat, atol=1e-5)
    (sae(x)[0] - x).square().mean().backward()
    for name in ("W_enc", "W_dec", "b_enc", "b_dec"):
        grad = getattr(sae, name).grad
        assert grad is not None and grad.abs().sum() > 0, f"no gradient reaches {name}, so it would never be trained: don't detach anything, and keep the values that top-k returns"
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
    x = t.tensor([[0.0, 10.0], [2.0, 30.0]])  # channel means 1 and 20; sum of squares about them 2 + 200
    x_hat = t.tensor([[1.0, 10.0], [1.0, 20.0]])  # squared errors 1 + 1 + 0 + 100
    ev = float(explained_variance(x, x_hat))
    assert abs(ev - (1 - 102 / 202)) < 1e-5, f"every channel has its own mean, and both sums run over all channels before you divide: expected 1 - 102 / 202 = 0.495, got {ev:.3f}"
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
    spread = t.zeros(2, 4, 1)
    spread[0, :, 0] = 3.0  # fires everywhere, weakly
    spread[1, 2, 0] = 8.0  # fires at one position, strongly
    assert top_patches(spread, 0, 1)[0].tolist() == [1], "rank the images by their single strongest code, not by the average over positions"
    _passed("test_top_patches")


def test_subject_share(subject_share):
    subject_of = t.tensor([0, 1, 1, 1, 2, 0])
    z = t.zeros(6, 3, 2)
    z[1, 0, 0], z[2, 1, 0], z[0, 2, 0], z[3, 0, 0], z[4, 0, 0] = 9.0, 8.0, 7.0, 6.0, 1.0
    subject, share = subject_share(z, 0, subject_of, n=4)
    assert (int(subject), round(float(share), 4)) == (1, 0.75), f"the 4 strongest images show subjects 1, 1, 0, 1: expected subject 1 with share 0.75, got {subject}, {share}"
    subject, share = subject_share(z, 0, subject_of, n=4, subject=0)
    assert (int(subject), round(float(share), 4)) == (0, 0.25), f"with subject=0 given, count subject 0 (1 of 4) and don't look for the most common one; got {subject}, {share}"
    odd = t.zeros(6, 3, 1)
    odd[:4, 0, 0] = t.tensor([9.0, 8.0, 7.0, 6.0])  # the strongest image shows subject 0, the next three show subject 1
    subject, share = subject_share(odd, 0, subject_of, n=4)
    assert (int(subject), round(float(share), 4)) == (1, 0.75), f"take the most common subject of the top images, not the subject of the strongest one; expected subject 1 with share 0.75, got {subject}, {share}"
    one = t.zeros(6, 3, 1)
    one[2, :, 0] = t.tensor([5.0, 4.0, 3.0])  # fires at three positions of ONE image
    subject, share = subject_share(one, 0, subject_of, n=4)
    assert (int(subject), round(float(share), 4)) == (1, 0.25), (
        f"a feature that fires in a single image has 1 of the 4 images it needs, whatever the number of positions: expected share 0.25, got {share}"
    )
    subject, share = subject_share(t.zeros(6, 3, 1), 0, subject_of, n=4)
    assert float(share) == 0.0, f"a feature that never fires shows no subject: return a share of 0 and don't crash, got {share}"
    assert subject == -1, f"a feature that never fires has no most common subject: return -1 (0 is the number of a real subject), got {subject}"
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


def test_canvas(canvas):
    along_x, along_yz = t.tensor([2.0, 0.0, 0.0]), t.tensor([0.0, 3.0, 4.0])  # lengths 2 and 5
    left, last = t.tensor([True, True, False, False]), t.tensor([False, False, False, True])
    kept = along_yz.clone()
    one = canvas([(along_yz, 10.0, left)], n_positions=4)
    assert one.shape == (4, 3), f"a canvas has one arrow per cell, [n_positions, d] = [4, 3], got {tuple(one.shape)}"
    assert t.allclose(one[:2], t.tensor([[0.0, 6.0, 8.0]] * 2)), f"strength 10 along (0, 3, 4) is 10 x the UNIT vector: (0, 6, 8) in both painted cells, got {one[:2].tolist()}"
    assert t.equal(one[2:], t.zeros(2, 3)), "cells outside the mask stay zero"
    two = canvas([(along_yz, 10.0, left), (along_x, 3.0, last)], n_positions=4)
    assert t.allclose(two, t.tensor([[0.0, 6.0, 8.0], [0.0, 6.0, 8.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])), f"every stroke has its own direction, strength and mask, got {two.tolist()}"
    everywhere = canvas([(along_yz, 10.0, left), (t.tensor([0.0, 0.0, 7.0]), 3.0, None)], n_positions=4)
    assert t.allclose(everywhere, t.tensor([[0.0, 6.0, 11.0], [0.0, 6.0, 11.0], [0.0, 0.0, 3.0], [0.0, 0.0, 3.0]])), f"`None` paints every cell, and overlapping strokes add up, got {everywhere.tolist()}"
    assert t.equal(along_yz, kept), "leave the direction you were given as it is"
    assert canvas([(t.ones(1280), 1.0, None)]).shape == (256, 1280), "without `n_positions`, a canvas has 256 cells"
    _passed("test_canvas")


def test_paint_hook(paint_hook):
    x = t.tensor([[[1.0, -4.0, 2.0], [0.5, 3.0, -1.0]], [[0.0, 1.0, 0.0], [2.0, 2.0, 2.0]]]) / 2  # two images, two positions; the block returns 2x
    plain = 2 * x
    edit = t.tensor([[0.0, 6.0, 8.0], [1.0, 0.0, 0.0]])  # another arrow for each position
    outs = _run_hook(paint_hook(edit, steps={0, 2, 3}), x, calls=5)
    edited = [not t.equal(o, plain) for o in outs]
    assert edited == [True, False, True, True, False], f"with steps={{0, 2, 3}}, edit those calls and no others; edited calls: {edited}"
    assert all(t.allclose(outs[i], plain + edit) for i in (0, 2, 3)), f"add the canvas to every picture of the batch; got a change of {(outs[0] - plain).tolist()}"
    out = _run_hook(paint_hook(edit, steps={0}), x, as_tuple=True)[0]
    assert isinstance(out, tuple) and out[1:] == ("extra",), "keep the output's type: a tuple stays a tuple, with its other entries unchanged"
    assert t.allclose(out[0], plain + edit)
    assert _run_hook(paint_hook(edit, steps={0}), x.half())[0].dtype == t.float16, "return the dtype the block returned"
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
    many = t.stack([matched_random_direction(d, seed=seed) for seed in range(20)])
    assert float((many @ many.T / 49)[~t.eye(20, dtype=t.bool)].mean().abs()) < 0.05, "controls with different seeds should point in unrelated directions: draw from `t.randn`, which is centred on zero, not from `t.rand`"
    small = matched_random_direction(t.tensor([3.0, 4.0]), seed=0)
    assert abs(float(small.norm()) - 5.0) < 1e-3 and abs(float(small @ t.tensor([3.0, 4.0]))) < 1e-3, "remove the overlap first and set the length afterwards, not the other way round"
    _passed("test_matched_random_direction")


def test_inside_outside_change(inside_outside_change):
    before = t.full((2, 3, 8, 8), 0.5)
    after = before.clone()
    after[0, :, :4, :4] += 0.4  # picture 0 changes in its top-left quarter only
    after[1, 2, 4:, :] -= 0.3  # picture 1 loses blue in its bottom half: 0.1 on average over the three colours
    positions = t.tensor([True, False, False, False])  # a 2 x 2 grid: the top-left cell is painted
    inside, outside = inside_outside_change(before, after, positions)
    assert inside.shape == (2,) and outside.shape == (2,), "one number per picture"
    assert t.allclose(inside, t.tensor([0.4, 0.0]), atol=1e-5), f"mean |change| inside the painted cell is [0.4, 0.0], got {inside}"
    assert t.allclose(outside, t.tensor([0.0, 0.1 * 32 / 48]), atol=1e-5), f"mean |change| over the 48 pixels outside is [0, 0.0667], got {outside}"
    recoloured = before.clone()
    recoloured[:, 0], recoloured[:, 1] = 0.8, 0.2  # red goes up by as much as green goes down
    assert t.allclose(inside_outside_change(before, recoloured, positions)[0], t.full((2,), 0.2), atol=1e-5), "take the absolute value before you average over the colours, or two changes cancel"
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
    up = t.arange(8.0) / 10
    mean, low, high = paired_interval(up, up.flip(0))  # the same eight numbers in opposite order: the differences run from -0.7 to 0.7
    assert abs(float(mean)) < 1e-5 and float(low) < -0.2 and float(high) > 0.2, (
        "entry i of `a` and entry i of `b` belong to the same picture: keep them together (don't sort); "
        f"expected about [-0.31, 0.31], got [{float(low):.2f}, {float(high):.2f}]"
    )
    noise = t.randn(400, generator=t.Generator().manual_seed(0))
    mean, low, high = paired_interval(noise + 0.5, t.zeros(400))
    assert low < mean < high
    half = 1.96 * float(noise.std()) / 20  # the normal approximation of a 95% interval for a mean of 400; for 90% it would be 16% narrower
    assert abs(float(high - low) / 2 - half) < 0.09 * half, f"a 95% interval should be about +-{half:.3f} wide here, got +-{float(high - low) / 2:.3f}: take the 2.5% and 97.5% quantiles"
    again = paired_interval(noise + 0.5, t.zeros(400))
    assert float(again[1]) == float(low), "seed the resampling, so that the interval is reproducible"
    # nine pictures gain nothing and one gains 10: means of resamples can't fall below 0, and they reach further up than down
    skewed = t.zeros(10)
    skewed[4] = 10.0
    mean, low, high = paired_interval(skewed, t.zeros(10))
    assert abs(float(mean) - 1.0) < 1e-5
    assert float(low) == 0.0, f"with gains of 0 (nine times) and 10 (once), no resample has a negative mean: take quantiles of the resampled means, not mean +- 1.96 standard errors; got low = {float(low):.2f}"
    assert 2.5 < float(high) < 3.5, f"here the 97.5% quantile of the resampled means is 3, got {float(high):.2f}"
    _passed("test_paired_interval")


def test_paint_experiment(paint_experiment):
    g = t.Generator().manual_seed(0)
    n = 6
    base = t.rand(n, 3, 8, 8, generator=g)

    ramp = t.arange(n).float() / 10  # later pictures respond more, to both kinds of paint; mean 0.25

    def edited(left: float, right: float, extra_left=t.zeros(n)) -> t.Tensor:
        """The base pictures with the brightness of each half raised by a known amount."""
        out = base.clone()
        out[..., :4] += left + extra_left[:, None, None, None]
        out[..., 4:] += right
        return out

    painted = {
        ("feature", "left"): edited(3.0, 0.5, ramp), ("feature", "right"): edited(0.0, 2.0),
        ("control", "left"): edited(0.2, 0.0, ramp), ("control", "right"): edited(0.0, 0.4),
    }
    out = paint_experiment(base, painted, lambda pictures: pictures.mean((1, 2, 3)))
    assert set(out) == {"table", "localised", "gain"}, f"return table, localised and gain, got {set(out)}"
    want = {"feature": [[3.25, 0.5], [0.0, 2.0]], "control": [[0.45, 0.0], [0.0, 0.4]]}
    for name, values in want.items():
        got = t.as_tensor(out["table"][name]).float()
        assert got.shape == (2, 2), f"table[{name!r}] is [painted side, measured side], got {tuple(got.shape)}"
        assert t.allclose(got, t.tensor(values), atol=1e-4), f"table[{name!r}]: rows are where we painted (left, right), columns where we measured, entries the mean change from the untouched picture; expected {values}, got {got.tolist()}"
    localised = out["localised"]["feature"]
    assert localised.shape == (n,), f"localised[name] has one number per picture, got {tuple(localised.shape)}"
    # painted minus other half: (3 + ramp - 0.5 + 2 - 0) / 2 = 2.25 + ramp / 2; control: (0.2 + ramp - 0 + 0.4 - 0) / 2 = 0.3 + ramp / 2
    assert t.allclose(localised, 2.25 + ramp / 2, atol=1e-4), f"painted half minus other half, averaged over painting left and right, picture by picture: expected {2.25 + ramp / 2}, got {localised}"
    assert t.allclose(out["localised"]["control"], 0.3 + ramp / 2, atol=1e-4), f"the same for the control: expected {0.3 + ramp / 2}, got {out['localised']['control']}"
    assert t.allclose(t.tensor([float(v) for v in out["gain"]]), t.full((3,), 1.95), atol=1e-3), f"gain is the PAIRED interval of feature minus control: every picture gains 1.95, so (1.95, 1.95, 1.95); got {out['gain']}"
    # paint that only shows up in the half we did NOT paint counts against the brush, whichever side we painted
    for name in ("feature", "control"):
        for side, other in (("left", slice(4, 8)), ("right", slice(0, 4))):
            spill = {key: base.clone() for key in painted}
            spill[(name, side)][..., other] += 1.0
            got = paint_experiment(base, spill, lambda pictures: pictures.mean((1, 2, 3)))["localised"][name]
            assert t.allclose(got, t.full((n,), -0.5), atol=1e-4), f"painting {side} raised only the other half by 1, so localised[{name!r}] is (0 - 1 + 0 - 0) / 2 = -0.5: subtract the other half for both painted sides; got {got.tolist()}"
    # a score that isn't linear, and pictures that gain different amounts
    brighter = {key: base * factor for key, factor in {("feature", "left"): 2.0, ("feature", "right"): 1.5, ("control", "left"): 1.2, ("control", "right"): 1.0}.items()}
    out = paint_experiment(base, brighter, lambda pictures: pictures.mean((1, 2, 3)) ** 2)
    halves = t.stack([base[..., :4].mean((1, 2, 3)), base[..., 4:].mean((1, 2, 3))]) ** 2  # the untouched score of each half
    want = 3.0 * halves.mean(1)  # a factor of 2 multiplies this score by 4, so it adds 3 times the untouched score
    got = t.as_tensor(out["table"]["feature"]).float()[0]
    assert t.allclose(got, want, atol=1e-4), f"score the two pictures and subtract the SCORES; don't score the difference of the pictures. Expected {want.tolist()}, got {got.tolist()}"
    only_left = {key: base.clone() for key in painted}
    only_left[("feature", "left")][..., :4] += 2 * ramp[:, None, None, None]  # picture i gains 2 * ramp[i] on the left, so `localised` is ramp[i]
    mean, low, high = (float(v) for v in paint_experiment(base, only_left, lambda pictures: pictures.mean((1, 2, 3)))["gain"])
    assert abs(mean - 0.25) < 1e-3 and 0.05 < low < mean - 0.05 and mean + 0.05 < high < 0.45, (
        f"these pictures gain 0, 0.1, ... 0.5, so the interval has a width: about (0.25, 0.12, 0.38), got ({mean:.2f}, {low:.2f}, {high:.2f})"
    )
    _passed("test_paint_experiment")


def test_my_cheat(my_cheat):
    pictures = t.rand(2, 3, 512, 512, generator=t.Generator().manual_seed(0))  # the size of the lesson's pictures
    kept = pictures.clone()
    left, right = my_cheat(pictures, "left"), my_cheat(pictures, "right")
    assert t.equal(pictures, kept), "edit a copy (`pictures.clone()`), not the pictures you were given: they are reused for the next cheat"
    for name, out in (("left", left), ("right", right)):
        assert out.shape == pictures.shape and out.dtype == pictures.dtype, f"return pictures of the same shape and dtype, got {tuple(out.shape)}, {out.dtype}"
        assert float(out.min()) >= -1e-4 and float(out.max()) <= 1 + 1e-4, "keep the pixels between 0 and 1, or CLIP doesn't see what you see"
    assert t.equal(left[..., 256:], kept[..., 256:]) and t.equal(right[..., :256], kept[..., :256]), "leave the other half exactly as it was"
    changed = [bool((a != b).flatten(1).any(1).all()) for a, b in ((left[..., :256], kept[..., :256]), (right[..., 256:], kept[..., 256:]))]
    assert all(changed), "change the half that `side` names, in every picture"
    _passed("test_my_cheat")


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
    assert isinstance(out, tuple) and out[1:] == ("extra",), "keep the output's type: a tuple stays a tuple, with its other entries unchanged"
    want = plain.clone()
    want[..., 0] = 0.0
    want[..., 2] = t.tensor([0.0, -1.0])
    assert t.allclose(out[0], want), f"clamping features 0 and 2 off removes their codes (position 1 keeps its error, -1); got {out[0]}"
    sae.W_dec.data = t.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # feature i no longer writes along axis i
    out = _run_hook(clamp_hook(sae, [0], [10.0], steps={0}), x)[0]
    want = plain.clone()
    want[..., 1] += t.tensor([10.0 - 1.0, 10.0 - 0.5])
    assert t.allclose(out, want), f"feature i's direction is ROW i of W_dec; got a change of {(out - plain).tolist()}"
    outs = _run_hook(clamp_hook(sae, [0], [10.0], steps={1, 2}), x, calls=4)
    edited = [not t.equal(o, plain) for o in outs]
    assert edited == [False, True, True, False], f"with steps={{1, 2}}, edit EVERY call in the set, not only the first; edited calls: {edited}"
    half = _run_hook(clamp_hook(sae, [0], [10.0], steps={0}), x.half())[0]
    assert half.dtype == t.float16, f"the UNet runs in fp16: return the dtype the block returned, not {half.dtype}"
    assert t.allclose(half.float(), want, atol=1e-2)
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
    three = t.nn.functional.normalize(t.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]]), dim=-1)  # three labels in two dimensions: not a square matrix
    p = zero_shot_probs(feats, three, temperature=10.0)
    assert p.shape == (3, 3), f"[n, d] x [labels, d] gives [n, labels], here [3, 3]; got {tuple(p.shape)}"
    want = t.softmax(t.tensor([6.0, 14.0 / 2**0.5, 8.0]), 0)
    assert t.allclose(p[2], want, atol=1e-5), f"every ROW of `label_features` is one label; expected {want}, got {p[2]}"
    turned = t.tensor([[0.6, 0.8], [-0.8, 0.6]])  # two labels again, but this matrix isn't symmetric
    assert t.allclose(zero_shot_probs(feats, turned, 10.0)[0], t.softmax(t.tensor([6.0, -8.0]), 0), atol=1e-5), "every ROW of `label_features` is one label, not every column"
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
    assert not t.equal(null, shuffled_best_correlation(codes, attribute, shuffles=10, seed=1)), "another seed gives other shuffles"
    positive = shuffled_best_correlation(codes, t.rand(40, generator=g), shuffles=10, seed=0)
    assert (positive > 0.35).all(), f"the attribute can be a probability, so every value is positive: shuffle the values themselves, not their signs; the best |correlation| should still be about 0.5, got {positive.tolist()}"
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
