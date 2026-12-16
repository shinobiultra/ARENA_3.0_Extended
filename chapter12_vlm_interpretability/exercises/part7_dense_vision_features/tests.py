"""Tests for [12.7] Dense Vision Features: DINO and SAM. Each compares your function with an independent computation
(hand-worked numbers, brute force, or a library routine) on a small fake model or small made-up arrays; none of them
needs a download or a GPU."""

import math
from types import SimpleNamespace
from typing import Callable

import numpy as np
import torch as t

# ---------------------------------------------------------------------------------------------------------------------
# Part 1: keep the spatial grid
# ---------------------------------------------------------------------------------------------------------------------


class _FakeViT:
    """Returns a recognisable token sequence: CLS, `n_reg` registers, then a 4 x 4 grid of patches."""

    def __init__(self, n_reg: int):
        self.config = SimpleNamespace(num_register_tokens=n_reg) if n_reg else SimpleNamespace()
        self.n_reg = n_reg

    def __call__(self, pixel_values, output_hidden_states=False):
        b = len(pixel_values)
        n = 1 + self.n_reg + 16
        base = t.arange(b * n * 2, dtype=t.float32).view(b, n, 2)
        final = base * 10  # "post-norm": a different tensor from the last layer's raw output
        out = SimpleNamespace(last_hidden_state=final)
        if output_hidden_states:
            out.hidden_states = (base * 0, base)
        return out


def test_patch_features(patch_features: Callable):
    for n_reg in [0, 4]:
        model, x = _FakeViT(n_reg), t.zeros(2, 3, 56, 56)
        out = patch_features(model, x)
        assert out.shape == (2, 4, 4, 2), f"{n_reg} registers: expected (2, 4, 4, 2), got {tuple(out.shape)}"
        raw = model(x, output_hidden_states=True)
        expected = raw.last_hidden_state[:, 1 + n_reg :].reshape(2, 4, 4, 2)
        assert t.equal(out, expected), (
            f"{n_reg} registers: drop the CLS token and the registers, keep the patches in row-major order"
        )
        pre = patch_features(model, x, pre_norm=True)
        expected_pre = raw.hidden_states[-1][:, 1 + n_reg :].reshape(2, 4, 4, 2)
        assert t.equal(pre, expected_pre), "pre_norm=True should read the last layer's output before the final norm"
    print("All tests in `test_patch_features` passed!")


def test_fit_pca(fit_pca: Callable, project_pca: Callable):
    g = t.Generator().manual_seed(0)
    x = t.randn(500, 3, generator=g) * t.tensor([5.0, 2.0, 0.5]) + t.tensor([1.0, -2.0, 3.0])
    mean, comps = fit_pca(x, 2)
    assert mean.shape == (3,) and comps.shape == (2, 3), f"mean (3,) and components (2, 3), got {mean.shape}, {comps.shape}"
    assert t.allclose(mean, x.mean(0), atol=1e-5), "mean should be the mean of the rows"
    assert t.allclose(comps @ comps.T, t.eye(2), atol=1e-4), "components should be orthonormal"
    # independent oracle: eigenvectors of the covariance matrix, largest eigenvalue first, up to sign
    evals, evecs = t.linalg.eigh(t.cov(x.T))
    expected = evecs[:, evals.argsort(descending=True)[:2]].T
    assert t.allclose(comps.abs(), expected.abs(), atol=1e-3), "components should be the top eigenvectors of the covariance"
    proj = project_pca(x, mean, comps)
    assert proj.shape == (500, 2)
    assert t.allclose(proj, (x - mean) @ comps.T, atol=1e-4), "project_pca(x) = (x - mean) @ components.T"
    assert proj[:, 0].var() > proj[:, 1].var(), "the first component should carry the most variance"
    print("All tests in `test_fit_pca` passed!")


def test_figure_ground_accuracy(figure_ground_accuracy: Callable):
    proj = t.tensor([[0.0, 0], [0, 1], [10, 0], [10, 1], [0, 2], [10, 2]])
    mask = t.tensor([False, False, True, True, False, True])
    acc = figure_ground_accuracy(proj, mask)
    assert math.isclose(float(acc), 1.0), f"two clean clusters should give 1.0, got {float(acc)}"
    # one point of each class is on the wrong side of the midpoint between the centroids
    proj = t.tensor([[0.0], [1], [2], [9], [10], [1.5], [8.5], [11]])
    mask = t.tensor([False, False, False, True, True, True, False, True])
    # centroids: background (0+1+2+8.5)/4 = 2.875, object (9+10+1.5+11)/4 = 7.875; midpoint 5.375
    # object 1.5 -> background side; background 8.5 -> object side: recall 3/4 and 3/4
    assert math.isclose(float(figure_ground_accuracy(proj, mask)), 0.75), "balanced accuracy of nearest-centroid"
    # an unbalanced case: balanced accuracy is the mean of the two recalls, not the share of patches
    proj = t.tensor([[0.0]] * 9 + [[10.0]])
    mask = t.tensor([False] * 9 + [True])
    assert math.isclose(float(figure_ground_accuracy(proj, mask)), 1.0)
    proj = t.tensor([[0.0]] * 8 + [[10.0], [0.0]])
    mask = t.tensor([False] * 8 + [True, True])
    # centroids: background 0, object 5; the object patch at 0 is called background: recalls 1 and 1/2
    assert math.isclose(float(figure_ground_accuracy(proj, mask)), 0.75), "use balanced accuracy (mean of two recalls)"
    print("All tests in `test_figure_ground_accuracy` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: warps and matches
# ---------------------------------------------------------------------------------------------------------------------


def test_warp_map(warp_map: Callable):
    ident = warp_map(flip=False, crop=1.0, angle=0.0, n=4)
    assert ident.shape == (4, 4, 2), f"expected (4, 4, 2), got {tuple(ident.shape)}"
    centres = (t.arange(4) + 0.5) / 4
    expected = t.stack(t.meshgrid(centres, centres, indexing="xy"), -1)  # [..., 0] = x (column), [..., 1] = y (row)
    assert t.allclose(ident, expected, atol=1e-6), "with no warp, each cell centre maps to itself, as (x, y) in [0, 1]"
    flip = warp_map(flip=True, crop=1.0, angle=0.0, n=4)
    assert t.allclose(flip[..., 0], 1 - expected[..., 0], atol=1e-6) and t.allclose(flip[..., 1], expected[..., 1], atol=1e-6), (
        "a horizontal flip mirrors x and leaves y"
    )
    crop = warp_map(flip=False, crop=0.5, angle=0.0, n=4)
    assert t.allclose(crop, 0.5 + 0.5 * (expected - 0.5), atol=1e-6), "crop=0.5 shows the central half: source = 0.5 + crop * (q - 0.5)"
    rot = warp_map(flip=False, crop=1.0, angle=90.0, n=4)
    q = expected - 0.5
    want = t.stack([-q[..., 1], q[..., 0]], -1) + 0.5  # R(90 degrees) = [[0, -1], [1, 0]] applied to (x, y)
    assert t.allclose(rot, want, atol=1e-5), "angle rotates by R = [[cos, -sin], [sin, cos]] acting on (x, y), about the centre"
    both = warp_map(flip=True, crop=0.5, angle=90.0, n=4)
    qf = q.clone()
    qf[..., 0] = -qf[..., 0]
    want = 0.5 + 0.5 * t.stack([-qf[..., 1], qf[..., 0]], -1)
    assert t.allclose(both, want, atol=1e-5), "order: flip first, then rotate (the crop is a scale, so it commutes with both)"
    print("All tests in `test_warp_map` passed!")


def test_true_patches(true_patches: Callable, warp_map: Callable):
    n = 4
    ident = warp_map(False, 1.0, 0.0, n)
    idx, valid = true_patches(ident, n)
    assert idx.shape == (16,) and valid.shape == (16,), "one entry per warped patch (flattened, row-major)"
    assert t.equal(idx, t.arange(16)) and valid.all(), "no warp: every patch is its own partner"
    idx, valid = true_patches(warp_map(True, 1.0, 0.0, n), n)
    want = t.tensor([r * 4 + (3 - c) for r in range(4) for c in range(4)])
    assert t.equal(idx[valid], want[valid]) and valid.all(), "flip: patch (r, c) comes from (r, 3 - c)"
    idx, valid = true_patches(warp_map(False, 1.0, 45.0, n), n)
    assert not valid.all() and valid.any(), "a 45 degree rotation of the photo leaves some cells with no source"
    # hand-picked: cell (0, 0) of a 45 degree rotation looks at the point (0.5 + 0.5 * -sqrt(2) ... ): outside the photo
    xy = warp_map(False, 1.0, 45.0, n)
    for k in range(16):
        x, y = xy.view(-1, 2)[k].tolist()
        inside = 0 <= x < 1 and 0 <= y < 1
        assert bool(valid[k]) == inside, f"cell {k} looks at ({x:.2f}, {y:.2f}); valid should be {inside}"
        if inside:
            assert int(idx[k]) == int(y * n) * n + int(x * n), f"cell {k}: the source patch is the cell containing ({x:.2f}, {y:.2f})"
    print("All tests in `test_true_patches` passed!")


def test_cosine_matches(cosine_matches: Callable):
    a = t.tensor([[4.0, 0], [0, 3], [-1, 0]])
    b = t.tensor([[0.0, 2], [-4, 0], [2, 0]])
    idx, score = cosine_matches(a, b)
    assert t.equal(idx, t.tensor([2, 0, 1])), f"best match in b for each row of a: [2, 0, 1], got {idx.tolist()}"
    assert t.allclose(score, t.ones(3), atol=1e-6), "cosine scores of exact matches are 1 (lengths don't matter)"
    g = t.Generator().manual_seed(0)
    a, b = t.randn(7, 5, generator=g), t.randn(9, 5, generator=g)
    idx, score = cosine_matches(a, b)
    full = t.nn.functional.cosine_similarity(a[:, None], b[None], dim=-1)
    assert t.equal(idx, full.argmax(1)) and t.allclose(score, full.max(1).values, atol=1e-5), "compare with pairwise cosine similarity"
    print("All tests in `test_cosine_matches` passed!")


def test_mutual_matches(mutual_matches: Callable):
    a = t.tensor([[1.0, 0], [0.9, 0.1], [0, 1]])
    b = t.tensor([[1.0, 0], [0, 1], [0, -1]])
    idx, mutual = mutual_matches(a, b)
    # a0 -> b0, a1 -> b0, a2 -> b1; b0 -> a0, b1 -> a2, b2 -> a0 or a1 (not used here)
    assert t.equal(idx, t.tensor([0, 0, 1]))
    assert t.equal(mutual, t.tensor([True, False, True])), f"a1 prefers b0 but b0 prefers a0: got {mutual.tolist()}"
    g = t.Generator().manual_seed(1)
    a, b = t.randn(30, 6, generator=g), t.randn(40, 6, generator=g)
    idx, mutual = mutual_matches(a, b)
    s = t.nn.functional.normalize(a, dim=-1) @ t.nn.functional.normalize(b, dim=-1).T
    want = t.tensor([int(s[:, int(s[i].argmax())].argmax()) == i for i in range(30)])
    assert t.equal(mutual, want), "a patch is mutual when its match's best match is the patch itself"
    print("All tests in `test_mutual_matches` passed!")


def test_correspondence_accuracy(correspondence_accuracy: Callable):
    n = 4
    # the "original" features are one-hot per cell; the "warped" copy has the cells mirrored (a horizontal flip)
    orig = t.eye(16)
    truth = t.tensor([r * 4 + (3 - c) for r in range(4) for c in range(4)])
    warped = orig[truth]
    valid = t.ones(16, dtype=t.bool)
    acc, coverage = correspondence_accuracy(warped, orig, truth, valid, n=n, tol=0)
    assert math.isclose(float(acc), 1.0) and math.isclose(float(coverage), 1.0), f"perfect features: got {float(acc)}, {float(coverage)}"
    # the wrong partner: shift every warped feature one cell to the right (4 of 16 wrap into the next row)
    shifted = orig[(truth + 1) % 16]
    acc, _ = correspondence_accuracy(shifted, orig, truth, valid, n=n, tol=0)
    assert math.isclose(float(acc), 0.0), f"every match is one cell off, so tol=0 gives 0, got {float(acc)}"
    acc, _ = correspondence_accuracy(shifted, orig, truth, valid, n=n, tol=1)
    assert float(acc) > 0.7, f"one cell off is within tol=1 (except across a row end), got {float(acc)}"
    expected = np.mean([max(abs(((int(truth[i]) + 1) % 16) // 4 - int(truth[i]) // 4), abs(((int(truth[i]) + 1) % 16) % 4 - int(truth[i]) % 4)) <= 1 for i in range(16)])
    assert math.isclose(float(acc), float(expected)), f"tol is a Chebyshev distance in cells: expected {expected}, got {float(acc)}"
    # a diagonal neighbour is within one cell (Chebyshev), though two steps away by Manhattan distance
    diag = orig[(truth + n + 1) % 16]
    acc, _ = correspondence_accuracy(diag, orig, truth, valid, n=n, tol=1)
    want = np.mean([
        max(abs(((int(k) + n + 1) % 16) // n - int(k) // n), abs(((int(k) + n + 1) % 16) % n - int(k) % n)) <= 1 for k in truth
    ])
    assert math.isclose(float(acc), float(want)), f"diagonal neighbours count at tol=1: expected {want}, got {float(acc)}"
    # invalid cells are left out of the score
    valid2 = valid.clone()
    valid2[:8] = False
    acc, coverage = correspondence_accuracy(warped, orig, truth, valid2, n=n, tol=0)
    assert math.isclose(float(acc), 1.0) and math.isclose(float(coverage), 0.5), "coverage is the share of all cells that were scored"
    # mutual=True keeps only mutual matches: duplicate features make some matches non-mutual
    dup = t.eye(16)[truth].clone()
    dup[1] = dup[0]
    acc_all, cov_all = correspondence_accuracy(dup, orig, truth, valid, n=n, tol=0, mutual=False)
    acc_mut, cov_mut = correspondence_accuracy(dup, orig, truth, valid, n=n, tol=0, mutual=True)
    assert float(cov_mut) < float(cov_all) == 1.0, "the mutual filter drops matches whose partner prefers another cell"
    assert float(acc_mut) >= float(acc_all), "among mutual pairs, accuracy can only go up here"
    print("All tests in `test_correspondence_accuracy` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: the norm artifact
# ---------------------------------------------------------------------------------------------------------------------


def test_norm_outliers(norm_outliers: Callable):
    tokens = t.ones(2, 4, 4, 3)
    tokens[0, 1, 2] *= 10
    tokens[1, 0, 0] *= 2.4
    tokens[1, 3, 3] *= 3.0
    out = norm_outliers(tokens, factor=2.5)
    assert out.shape == (2, 4, 4) and out.dtype == t.bool, f"expected a (2, 4, 4) boolean mask, got {out.dtype} {tuple(out.shape)}"
    want = t.zeros(2, 4, 4, dtype=t.bool)
    want[0, 1, 2] = True
    want[1, 3, 3] = True
    assert t.equal(out, want), f"outliers are tokens whose norm exceeds factor x their image's median norm; got {out.nonzero().tolist()}"
    # the median is taken per image: a photo of big tokens is not all outliers
    big = t.cat([tokens, 100 * t.ones(1, 4, 4, 3)])
    assert not norm_outliers(big, 2.5)[2].any(), "use each image's own median norm"
    print("All tests in `test_norm_outliers` passed!")


def test_ridge_probe(ridge_probe: Callable):
    g = t.Generator().manual_seed(0)
    w = t.randn(4, 3, generator=g)
    x = t.randn(200, 4, generator=g)
    y = x @ w + 2.0
    pred = ridge_probe(x, y, x[:10], lam=1e-6)
    assert pred.shape == (10, 3), f"one score per output for each test row, got {tuple(pred.shape)}"
    assert t.allclose(pred, y[:10], atol=1e-3), "with noiseless linear targets and a tiny penalty, ridge recovers them (with an intercept)"
    # the intercept is not penalised: a huge penalty shrinks the weights to zero but leaves the mean target
    pred = ridge_probe(x, y, x[:5], lam=1e9)
    assert t.allclose(pred, y.mean(0).expand(5, 3), atol=1e-2), "a huge penalty should leave only the (unpenalised) intercept"
    from sklearn.linear_model import Ridge

    x2, y2 = t.randn(60, 5, generator=g), t.randn(60, 2, generator=g)
    ref = Ridge(alpha=3.0).fit(x2.numpy(), y2.numpy()).predict(x2[:6].numpy())
    assert np.allclose(ridge_probe(x2, y2, x2[:6], lam=3.0).numpy(), ref, atol=1e-4), "should match sklearn's Ridge(alpha=lam)"
    print("All tests in `test_ridge_probe` passed!")


def test_group_probe(group_probe: Callable):
    g = t.Generator().manual_seed(0)
    n_img = 40
    cls = t.arange(n_img) % 4
    image_of = t.arange(400) % n_img
    centres = t.randn(4, 6, generator=g) * 4
    x = centres[cls[image_of]] + 0.3 * t.randn(400, 6, generator=g)
    onehot = t.nn.functional.one_hot(cls, 4).float()
    train_images = t.arange(n_img) < 20
    acc = group_probe(x, onehot[image_of], image_of, train_images, n=100, kind="class", lam=1.0, seed=0)
    assert float(acc) > 0.95, f"tokens that identify their photo's class should be probed almost perfectly, got {float(acc)}"
    # the test tokens must come from photos the probe wasn't fitted on: with train photos holding all of one class,
    # a probe can't be right about the others
    train_only_two = (cls == 0) | (cls == 1)
    train_images2 = train_only_two & (t.arange(n_img) < 20)
    acc = group_probe(x, onehot[image_of], image_of, train_images2, n=100, kind="class", lam=1.0, seed=0)
    assert float(acc) < 0.7, f"test tokens are from the other photos; classes 2 and 3 never appear in training, got {float(acc)}"
    colour = x[:, :3]
    r2 = group_probe(x, colour, image_of, train_images, n=100, kind="colour", lam=1.0, seed=0)
    assert float(r2) > 0.95, f"a probe for a linear function of the tokens has R^2 near 1, got {float(r2)}"
    r2_shuffled = group_probe(x, colour[t.randperm(400, generator=g)], image_of, train_images, n=100, kind="colour", lam=1.0, seed=0)
    assert float(r2_shuffled) < 0.2, f"shuffled targets can't be predicted, got R^2 {float(r2_shuffled)}"
    print("All tests in `test_group_probe` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: SAM
# ---------------------------------------------------------------------------------------------------------------------


def test_prompt_point(prompt_point: Callable):
    mask = np.zeros((20, 30), dtype=bool)
    mask[4:16, 5:25] = True
    x, y = prompt_point(mask)
    assert mask[int(y), int(x)], "the prompt point has to lie on the object"
    assert abs(x - 14.5) <= 6 and abs(y - 9.5) <= 1.5, f"the point should be deep inside the object, got ({x}, {y})"
    # an L shape: the centre of mass is outside the object, the deepest point isn't
    mask = np.zeros((40, 40), dtype=bool)
    mask[0:40, 0:6] = True
    mask[34:40, 0:40] = True
    x, y = prompt_point(mask)
    assert mask[int(y), int(x)], f"for an L shaped object the mean position is off the object; the point ({x}, {y}) must be on it"
    print("All tests in `test_prompt_point` passed!")


def test_mask_iou(mask_iou: Callable):
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[:5] = True
    b[:, :5] = True
    # a = top half (50), b = left half (50), overlap 25, union 75
    assert math.isclose(float(mask_iou(a, b)), 25 / 75), "intersection over union"
    assert math.isclose(float(mask_iou(a, a)), 1.0)
    assert math.isclose(float(mask_iou(a, ~a)), 0.0)
    batch = mask_iou(np.stack([a, a]), np.stack([b, a]))
    assert np.allclose(batch, [25 / 75, 1.0]), f"a stack of masks gives one IoU each, got {batch}"
    empty = np.zeros((10, 10), dtype=bool)
    assert float(mask_iou(empty, empty)) == 0.0, "two empty masks: define the IoU as 0, not nan"
    print("All tests in `test_mask_iou` passed!")


def test_replace_region(replace_region: Callable):
    g = t.Generator().manual_seed(0)
    emb = t.randn(3, 5, 6, 6, generator=g)
    donor = t.randn(3, 5, 6, 6, generator=g)
    region = t.zeros(3, 6, 6, dtype=t.bool)
    region[:, 1:3, 2:5] = True
    region[1] = False
    before = emb.clone()
    out = replace_region(emb, donor, region)
    assert t.equal(emb, before), "don't change the embeddings in place"
    assert out.shape == emb.shape
    for i in range(3):
        for r in range(6):
            for c in range(6):
                want = donor[i, :, r, c] if region[i, r, c] else emb[i, :, r, c]
                assert t.equal(out[i, :, r, c], want), f"photo {i}, cell ({r}, {c}): {'donor' if region[i, r, c] else 'original'} expected"
    print("All tests in `test_replace_region` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Bonus: metamers
# ---------------------------------------------------------------------------------------------------------------------


def test_synthesise(synthesise: Callable):
    g = t.Generator().manual_seed(0)
    weight = t.randn(3 * 4 * 4, 10, generator=g) / 4
    feature_fn = lambda x: x.flatten(1) @ weight  # noqa: E731  (a differentiable stand-in for a vision model)
    truth = t.randn(2, 3, 4, 4, generator=g)
    target = feature_fn(truth)
    image, losses = synthesise(feature_fn, target, truth.shape, steps=300, lr=0.05, seed=0)
    assert image.shape == truth.shape, f"the synthesised photos have the shape you asked for, got {tuple(image.shape)}"
    assert not image.requires_grad, "return a plain tensor, detached from the graph"
    assert len(losses) == 300 and losses[-1] < 0.05 * losses[0], f"the loss should fall by 20x or more, got {losses[0]:.3f} -> {losses[-1]:.3f}"
    error = ((feature_fn(image) - target) ** 2).mean() / (target**2).mean()
    assert error < 0.05, f"the synthesised photos' features should match the target's, relative error {float(error):.3f}"
    again, _ = synthesise(feature_fn, target, truth.shape, steps=300, lr=0.05, seed=0)
    other, _ = synthesise(feature_fn, target, truth.shape, steps=300, lr=0.05, seed=1)
    assert t.allclose(image, again), "same seed, same photos"
    assert not t.allclose(image, other, atol=1e-3), "a different seed starts from different noise, so it ends somewhere else"
    print("All tests in `test_synthesise` passed!")
