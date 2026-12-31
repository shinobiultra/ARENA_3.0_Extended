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


def _pair_by_hand(ratio, patches, clean, factor, ordinary):
    """Brute force over every pair of cells, written without any grid arithmetic shortcuts."""
    n = len(ratio)
    giants = [(float(ratio[r, c]), (r, c)) for r in range(n) for c in range(n) if clean[r, c] and ratio[r, c] > factor]
    if not giants:
        return None
    giant = max(giants)[1]
    near = [
        (float(((patches[r, c] - patches[giant]) ** 2).sum()), (r, c))
        for r in range(n)
        for c in range(n)
        if (r, c) != giant and abs(r - giant[0]) <= 1 and abs(c - giant[1]) <= 1 and clean[r, c] and ratio[r, c] < ordinary
    ]
    return (giant, min(near)[1]) if near else None


def _as_cells(pair):
    return None if pair is None else tuple((int(r), int(c)) for r, c in pair)


def test_find_pair(find_pair: Callable):
    n = 5
    ratio, clean = t.ones(n, n), t.ones(n, n, dtype=t.bool)
    patches = t.arange(n * n, dtype=t.float32).view(n, n, 1).expand(n, n, 3) * 10
    ratio[2, 2] = 4.0
    patches = patches.clone()
    patches[3, 3] = patches[2, 2] + 1  # the diagonal neighbour looks most like the giant
    patches[0, 0] = patches[2, 2]  # looks identical, but isn't a neighbour
    got = _as_cells(find_pair(ratio, patches, clean))
    assert got == ((2, 2), (3, 3)), (
        f"expected the giant (2, 2) and its most similar-looking neighbour (3, 3), got {got}. All eight neighbours count, "
        "diagonal ones too, and nothing farther away"
    )
    # a second giant next door can't be the ordinary twin, however similar it looks
    ratio2 = ratio.clone()
    ratio2[3, 3] = 3.0
    got = _as_cells(find_pair(ratio2, patches, clean))
    assert got == _pair_by_hand(ratio2, patches, clean, 2.5, 1.5), f"the twin must be ordinary (ratio below `ordinary`), got {got}"
    # a patch that touches the object is out, as a giant and as a twin
    clean2 = clean.clone()
    clean2[3, 3] = False
    got = _as_cells(find_pair(ratio, patches, clean2))
    assert got == _pair_by_hand(ratio, patches, clean2, 2.5, 1.5), f"the twin must be a clean patch, got {got}"
    clean3, ratio3 = clean.clone(), ratio.clone()
    ratio3[0, 4], clean3[0, 4] = 5.0, False
    got = _as_cells(find_pair(ratio3, patches, clean3))
    assert got == ((2, 2), (3, 3)), f"the largest token here touches the object: take the largest *clean* one, (2, 2); got {got}"
    # at the edge of the grid: cell (1, 4) and cell (2, 0) are consecutive in memory but not neighbours
    ratio4, patches4 = t.ones(n, n), patches.clone()
    ratio4[1, 4] = 4.0
    patches4[2, 0] = patches4[1, 4]
    got = _as_cells(find_pair(ratio4, patches4, clean))
    assert got == _pair_by_hand(ratio4, patches4, clean, 2.5, 1.5), f"(2, 0) isn't next to (1, 4): don't wrap around the grid's edge; got {got}"
    assert find_pair(t.ones(n, n), patches, clean) is None, "a photo without a giant gives None"
    alone = t.zeros(n, n, dtype=t.bool)
    alone[2, 2] = True
    assert find_pair(ratio, patches, alone) is None, "a giant without a clean, ordinary neighbour gives None"
    g = t.Generator().manual_seed(0)
    for _ in range(50):
        ratio, patches = 4 * t.rand(6, 6, generator=g), t.randn(6, 6, 4, generator=g)
        clean = t.rand(6, 6, generator=g) > 0.3
        got, want = _as_cells(find_pair(ratio, patches, clean)), _pair_by_hand(ratio, patches, clean, 2.5, 1.5)
        assert got == want, f"on a random photo: expected {want}, got {got}"
    print("All tests in `test_find_pair` passed!")


def test_paired_probe(paired_probe: Callable):
    g = t.Generator().manual_seed(0)
    n, k = 240, 4
    cls = t.randint(0, k, (n,), generator=g)
    y = t.nn.functional.one_hot(cls, k).float()
    is_fit = t.rand(n, generator=g) < 0.6
    truth = cls[~is_fit]
    codes = t.randn(k, 8, generator=g)
    noise = lambda size: size * t.randn(n, 8, generator=g)  # noqa: E731
    share = lambda guess: (guess == truth).float().mean().item()  # noqa: E731
    knows, silent = 5 * codes[cls] + noise(0.3), noise(1.0)
    guess_a, guess_b = paired_probe(knows, silent, y, is_fit)
    assert guess_a.shape == guess_b.shape == truth.shape, (
        f"one class per *test* photo ({len(truth)} of them), got {tuple(guess_a.shape)} and {tuple(guess_b.shape)}"
    )
    assert not guess_a.is_floating_point() and guess_a.dtype != t.bool, f"return class numbers (an argmax), got {guess_a.dtype}"
    assert share(guess_a) > 0.95, f"the first tokens hold the class, so their probe should nearly always be right, got {share(guess_a):.2f}"
    assert share(guess_b) < 0.5, f"the second tokens are noise, so about 1 guess in {k} is right on test photos, got {share(guess_b):.2f}"
    # each kind of token needs its own probe: here both hold the class, but in different directions
    other = 5 * t.randn(k, 8, generator=g)[cls] + noise(0.3)
    guess_a, guess_b = paired_probe(knows, other, y, is_fit)
    assert min(share(guess_a), share(guess_b)) > 0.95, (
        "here both kinds of token hold the class, each in directions of its own, so each needs its own probe; "
        f"got {share(guess_a):.2f} and {share(guess_b):.2f}"
    )
    from sklearn.linear_model import Ridge

    mixed = codes[cls] + noise(1.0)
    for name, guess, x in zip(["first", "second"], paired_probe(mixed, silent, y, is_fit, lam=3.0), [mixed, silent]):
        ref = Ridge(alpha=3.0).fit(x[is_fit].numpy(), y[is_fit].numpy()).predict(x[~is_fit].numpy()).argmax(1)
        assert (guess == t.from_numpy(ref)).float().mean() > 0.98, (
            f"the {name} guesses should be those of a ridge probe fitted on the fit photos only, in the order of the test photos"
        )
    print("All tests in `test_paired_probe` passed!")


def test_paired_gap(paired_gap: Callable):
    a = t.tensor([True] * 60 + [False] * 40)
    b = t.tensor([True] * 40 + [False] * 60)
    gap, low, high = (float(v) for v in paired_gap(a, b))
    assert math.isclose(gap, 0.2, abs_tol=1e-6), f"60 right against 40 right out of 100: the gap is 0.20, got {gap:.3f}"
    # differences: 20 photos at +1, 80 at 0, so the standard error is sqrt(0.2 * 0.8 / 100) = 0.04
    assert abs(low - 0.125) < 0.012 and abs(high - 0.28) < 0.012, f"expected an interval near (0.12, 0.28), got ({low:.3f}, {high:.3f}). Draw *photos*, and keep each photo's two answers together"
    # the same two accuracies, but the photos that the probes get right hardly overlap: the interval must be wider
    c = t.tensor([False] * 40 + [True] * 60)
    d = t.tensor([True] * 40 + [False] * 60)
    gap2, low2, high2 = (float(v) for v in paired_gap(c, d))
    assert math.isclose(gap2, 0.2, abs_tol=1e-6)
    assert high2 - low2 > 1.8 * (high - low), "two probes that are right on different photos have a less certain gap than two that agree: resample photos, not each probe on its own"
    # ten times as many photos give a finer interval, which tells 95% from 90%
    _, low, high = (float(v) for v in paired_gap(a.repeat(10), b.repeat(10)))
    assert abs(low - 0.1755) < 0.002 and abs(high - 0.2255) < 0.002, (
        f"with 1,000 photos the interval should be near (0.175, 0.225), got ({low:.3f}, {high:.3f}). Are these the 2.5% and 97.5% quantiles of the draws?"
    )
    same = [float(v) for v in paired_gap(a, a)]
    assert same == [0.0, 0.0, 0.0], f"a probe compared with itself has a gap of exactly 0 in every draw, got {same}"
    g = t.Generator().manual_seed(0)
    u = t.rand(80, generator=g)
    gap, low, high = (float(v) for v in paired_gap(u + 0.25, u))
    assert abs(gap - 0.25) < 1e-5 and abs(low - 0.25) < 1e-4 and abs(high - 0.25) < 1e-4, (
        f"scores can be any numbers, not only True and False: if every photo scores 0.25 more, the gap is 0.25 in every draw, got {gap:.3f} ({low:.3f} to {high:.3f})"
    )
    print("All tests in `test_paired_gap` passed!")


def test_many_token_guesses(many_token_guesses: Callable):
    g = t.Generator().manual_seed(0)
    n, cells, k_classes, d = 60, 30, 3, 6
    cls = t.arange(n) % k_classes
    y = t.nn.functional.one_hot(cls, k_classes).float()
    codes = 3 * t.randn(k_classes, d, generator=g)
    tokens = codes[cls][:, None] + 0.3 * t.randn(n, cells, d, generator=g)
    usable = t.rand(n, cells, generator=g) < 0.5
    tokens[~usable] = codes[(cls + 1) % k_classes][:, None].expand(-1, cells, -1)[~usable]  # unusable tokens say the wrong class
    x_test = codes[cls] + 0.3 * t.randn(n, d, generator=g)
    share = lambda guess: (guess == cls).float().mean().item()  # noqa: E731
    for k in (1, 5, 100):
        guess = many_token_guesses(tokens, usable, y, x_test, k)
        assert guess.shape == (n,), f"one class per row of x_test ({n}), got {tuple(guess.shape)}"
        assert share(guess) > 0.95, f"k={k}: right on {share(guess):.2f} of the rows. Use only tokens where `usable` is true, and give each token its own photo's y"
    # how many tokens of each photo does the probe see? Tokens are one-hot per photo, so the ridge solution tells
    m = 12
    eye = t.eye(m)[:, None].expand(m, cells, m).clone()
    usable = t.ones(m, cells, dtype=t.bool)
    usable[0, 2:] = False  # photo 0 has two usable tokens
    y = t.zeros(m, 2)
    y[0, 0] = 1.0
    y[1:, 1] = 1.0
    for k in (1, 4):
        for lam in (0.5, 5.0, 50.0):
            counts = t.tensor([min(k, 2)] + [k] * (m - 1))
            x, target = t.eye(m).repeat_interleave(counts, 0).double(), y.repeat_interleave(counts, 0).double()
            xc, yc = x - x.mean(0), target - target.mean(0)
            w = t.linalg.solve(xc.T @ xc + lam * t.eye(m, dtype=t.float64), xc.T @ yc)
            probe = t.linspace(0, 3, 40)[:, None] * t.eye(m)[0]  # more and more of photo 0's direction
            want = ((probe.double() - x.mean(0)) @ w + target.mean(0)).argmax(1)
            got = many_token_guesses(eye, usable, y, probe, k, lam=lam)
            assert t.equal(got, want), f"k={k}: the probe should be fitted on min(k, number of usable tokens) tokens of every photo"
    # the k tokens are drawn at random over the grid: in the top row every token says the wrong class
    tokens = codes[cls][:, None] + 0.3 * t.randn(n, cells, d, generator=g)
    tokens[:, :6] = codes[(cls + 1) % k_classes][:, None]
    usable = t.ones(n, cells, dtype=t.bool)
    y = t.nn.functional.one_hot(cls, k_classes).float()
    got = share(many_token_guesses(tokens, usable, y, x_test, 5))
    assert got > 0.95, f"draw the k tokens of a photo at random, not the first k: right on only {got:.2f} of the rows"
    print("All tests in `test_many_token_guesses` passed!")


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
