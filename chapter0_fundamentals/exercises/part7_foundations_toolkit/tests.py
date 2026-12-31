import math
from typing import Callable

import numpy as np
import torch as t


def test_kl_divergence(kl_divergence: Callable):
    P, Q = t.tensor([0.9, 0.1]), t.tensor([0.5, 0.5])
    # Hand values: H(P) = 0.325083, H(P, Q) = 0.693147, so KL(P || Q) = 0.368064; and KL(Q || P) = 0.510826.
    t.testing.assert_close(kl_divergence(P, Q), t.tensor(0.368064), atol=1e-6, rtol=0)
    assert abs(kl_divergence(Q, P).item() - 0.510826) < 1e-6, (
        f"KL(Q || P) should be 0.510826, got {kl_divergence(Q, P).item():.6f}. Are the arguments the right way round?"
    )
    t.testing.assert_close(kl_divergence(P, P), t.tensor(0.0))
    # An outcome p never produces contributes nothing, whatever q says: this is just log 2.
    t.testing.assert_close(kl_divergence(t.tensor([1.0, 0.0]), t.tensor([0.5, 0.5])), t.tensor(math.log(2)))
    # ... even when q rules it out too.
    t.testing.assert_close(kl_divergence(t.tensor([1.0, 0.0]), t.tensor([1.0, 0.0])), t.tensor(0.0))
    # q rules out something p produces: infinitely surprised.
    got = kl_divergence(t.tensor([0.5, 0.5]), t.tensor([1.0, 0.0])).item()
    assert got == math.inf, f"p puts mass where q has none, so KL should be infinite, got {got}"
    # Batched over leading dimensions, and never negative.
    gen = t.Generator().manual_seed(0)
    p = t.randn(4, 7, 10, generator=gen).softmax(-1)
    q = t.randn(4, 7, 10, generator=gen).softmax(-1)
    out = kl_divergence(p, q)
    assert out.shape == (4, 7), f"Expected shape (4, 7), got {tuple(out.shape)}"
    assert (out >= 0).all(), "KL divergence is never negative"
    expected = (p * (p / q).log()).sum(-1)
    t.testing.assert_close(out, expected)
    print("All tests in `test_kl_divergence` passed!")


def _correlated(n: int = 60, d: int = 4, seed: int = 0) -> t.Tensor:
    gen = t.Generator().manual_seed(seed)
    mixing = t.randn(d, d, generator=gen, dtype=t.float64)
    # A big offset: PCA must centre the data, or its first direction is just "towards the mean".
    offset = t.tensor([10.0, -5.0, 3.0, 8.0], dtype=t.float64).repeat(d // 4 + 1)[:d]
    return t.randn(n, d, generator=gen, dtype=t.float64) @ mixing + offset


def test_pca_svd(pca_svd: Callable):
    for n, d, k, seed in ((60, 4, 3, 0), (45, 9, 2, 1), (8, 20, 5, 2)):  # the last one has more features than examples
        _check_pca(pca_svd, _correlated(n, d, seed), k)
    X = _correlated(60, 4, 0)
    _, all_ratios, _ = pca_svd(X, 4)
    assert abs(all_ratios.sum().item() - 1) < 1e-8, f"with k = d the ratios must sum to 1, got {all_ratios.sum():.6f}"
    assert (all_ratios[:-1] >= all_ratios[1:]).all(), "components should come in decreasing order of variance"
    print("All tests in `test_pca_svd` passed!")


def _check_pca(pca_svd: Callable, X: t.Tensor, k: int):
    from sklearn.decomposition import PCA

    n, d = X.shape
    components, ratios, projections = pca_svd(X, k)
    assert components.shape == (k, d), f"components should have shape {(k, d)}, got {tuple(components.shape)}"
    assert ratios.shape == (k,), f"explained-variance ratios should have shape {(k,)}, got {tuple(ratios.shape)}"
    assert projections.shape == (n, k), f"projections should have shape {(n, k)}, got {tuple(projections.shape)}"
    ref = PCA(n_components=k).fit(X.numpy())
    t.testing.assert_close(ratios.numpy(), ref.explained_variance_ratio_, atol=1e-8, rtol=1e-6)
    for i in range(k):
        cosine = float(components[i].numpy() @ ref.components_[i])
        assert abs(abs(cosine) - 1) < 1e-6, (
            f"component {i} should match scikit-learn's up to sign (|cosine| = 1), got |cosine| = {abs(cosine):.4f}. "
            "Did you subtract the mean of each feature first?"
        )
        sign = math.copysign(1, cosine)
        t.testing.assert_close(
            projections[:, i].numpy() * sign, ref.transform(X.numpy())[:, i], atol=1e-6, rtol=1e-6
        )


def test_effective_rank(effective_rank: Callable):
    gen = t.Generator().manual_seed(1)
    n = 500

    def orthonormal_centred(d: int) -> t.Tensor:
        M = t.randn(n, d, generator=gen, dtype=t.float64)
        Q, _ = t.linalg.qr(M - M.mean(0))
        return Q  # orthonormal columns with mean zero

    # Isotropic: a sample covariance of exactly the identity uses all d directions equally.
    X = math.sqrt(n - 1) * orthonormal_centred(8)
    assert abs(float(effective_rank(X)) - 8) < 1e-6, (
        f"A covariance equal to the identity in 8 dimensions should have effective rank 8, got {float(effective_rank(X)):.4f}"
    )
    # A known spectrum: variances (4, 2, 1, 1) share 0.5, 0.25, 0.125, 0.125 of the total.
    lam = np.array([4.0, 2.0, 1.0, 1.0])
    p = lam / lam.sum()
    expected = float(np.exp(-(p * np.log(p)).sum()))
    X = math.sqrt(n - 1) * orthonormal_centred(4) * t.tensor(np.sqrt(lam))
    got = float(effective_rank(X))
    assert abs(got - expected) < 1e-6, f"variances (4, 2, 1, 1) should give effective rank {expected:.4f}, got {got:.4f}"
    # Rank one: every row is a multiple of one vector (plus an offset the function must ignore).
    X = t.randn(50, 1, generator=gen, dtype=t.float64) * t.randn(1, 6, generator=gen, dtype=t.float64) + 3.0
    got = float(effective_rank(X))
    assert abs(got - 1) < 1e-6, f"Rank-one data should have effective rank 1, got {got:.6f}"
    # Not changed by rotating or rescaling the data.
    X = _correlated(100, 4, seed=3)
    Q, _ = t.linalg.qr(t.randn(4, 4, generator=gen, dtype=t.float64))
    assert abs(float(effective_rank(X)) - float(effective_rank(5.0 * X @ Q))) < 1e-8, (
        "Effective rank should not change when you rotate or rescale the data"
    )
    print("All tests in `test_effective_rank` passed!")


def test_matched_pairs(matched_pairs: Callable):
    words = ["cat", "hedgehog", "bread", "otter", "happy"]
    n_tokens = np.array([1, 3, 1, 2, 1])

    def vectors_of(words, front):
        """A stand-in for GPT-2: the row says which word it got and whether a newline stood in front."""
        assert front in ("", "\n"), f"the text in front should be '' or a newline, got {front!r}"
        return t.tensor([[float(len(word)), float(ord(word[0])), float(front == "\n")] for word in words])

    out = matched_pairs(words, n_tokens, vectors_of)
    assert out.shape == (6, 3), f"3 of the 5 words are one token, each used twice, so 6 rows; got shape {tuple(out.shape)}"
    expected = [[3.0, ord("c")], [5.0, ord("b")], [5.0, ord("h")]]
    assert out[:3, 2].tolist() == [0.0] * 3, "the top half should be the words alone"
    assert out[3:, 2].tolist() == [1.0] * 3, "the bottom half should be the words behind a newline"
    for half, name in ((out[:3], "top"), (out[3:], "bottom")):
        assert half[:, :2].tolist() == expected, f"the {name} half should hold cat, bread and happy, the one-token words, in that order"
    print("All tests in `test_matched_pairs` passed!")


def test_probe_by_directions(probe_by_directions: Callable):
    keys = {"top components", "random directions", "shuffled labels"}
    rng = np.random.default_rng(0)
    n, d = 400, 40
    labels = rng.integers(0, 2, size=n)
    signal = t.tensor(rng.normal(size=(n, d)))
    signal[:, 0] += t.tensor(5.0 * (2 * labels - 1))  # the loudest direction carries the label ...
    rotation = t.linalg.qr(t.tensor(rng.normal(size=(d, d))))[0]
    signal = signal @ rotation + 3.0  # ... and no single column does
    runs = [probe_by_directions(signal, labels, [1, d // 2, d], seed) for seed in range(4)]
    for run in runs:
        assert set(run) == keys, f"the dictionary should have the keys {sorted(keys)}, got {sorted(run)}"
        assert all(len(values) == 3 for values in run.values()), "each list needs one accuracy for each k in ks"
    top, random, shuffled = (np.array([run[key] for run in runs]).mean(0) for key in ("top components", "random directions", "shuffled labels"))
    assert (top > 0.97).all(), f"component 1 carries the label here, so every k should give about 1.0; got {top.round(2)}"
    assert random[0] < 0.9, f"one random direction shouldn't find the label nearly as well as component 1; got {random[0]:.2f} on average"
    assert random[1] > 0.85 and random[2] > 0.95, f"{d // 2} and {d} random directions out of {d} should catch most of the label; got {random[1:].round(2)}"
    assert (abs(shuffled - 0.5) < 0.1).all(), f"with shuffled labels a probe should be right about half the time; got {shuffled.round(2)}"

    # The label is in the loudest direction of the training rows. The test rows have a far louder one that the training
    # rows don't have at all: PCA on all rows picks that one instead.
    from part7_foundations_toolkit.utils import half_split

    for seed in range(2):
        X = t.tensor(rng.normal(size=(n, 6)))
        X[:, 0] += t.tensor(5.0 * (2 * labels - 1))
        train, test = half_split(n, seed)
        X[train, 5] = 0.0
        X[test, 5] = t.tensor(rng.normal(size=len(test)) * 100)
        got = probe_by_directions(X, labels, [1], seed)["top components"][0]
        assert got > 0.97, f"the test rows influenced the directions: fit PCA on the training rows only (accuracy {got:.2f}, expected about 1.0)"
    print("All tests in `test_probe_by_directions` passed!")


def test_conditional_neighbour_probs(conditional_neighbour_probs: Callable):
    fn = conditional_neighbour_probs
    X = t.tensor([[0.0], [1.0], [10.0]])
    P = fn(X, t.ones(3))
    t.testing.assert_close(P.diagonal(), t.zeros(3))
    t.testing.assert_close(P.sum(-1), t.ones(3))
    assert P[0, 1] > 0.999, "point 0 should almost surely pick its close neighbour (point 1)"
    # Equal distances: every other point is equally likely, so the row is uniform whatever sigma is.
    E = t.eye(5)
    for s in (0.1, 1.0, 10.0):
        t.testing.assert_close(fn(E, t.full((5,), s)), (1 - t.eye(5)) / 4)
    # Brute force with a different sigma for every point. One shared sigma cannot pass this.
    gen = t.Generator().manual_seed(0)
    Y = t.randn(12, 3, generator=gen, dtype=t.float64)
    sigmas = 0.3 + 2 * t.rand(12, generator=gen, dtype=t.float64)
    got = fn(Y, sigmas)
    for i in range(12):
        weights = [0.0 if j == i else math.exp(-float((Y[i] - Y[j]).pow(2).sum()) / (2 * float(sigmas[i]) ** 2)) for j in range(12)]
        row = t.tensor(weights, dtype=t.float64)
        row = row / row.sum()
        assert t.allclose(got[i], row, atol=1e-8), (
            f"row {i} is wrong: each point needs its own width sigmas[{i}] = {float(sigmas[i]):.3f}"
        )
    print("All tests in `test_conditional_neighbour_probs` passed!")


def test_tsne_loss(tsne_loss: Callable):
    gen = t.Generator().manual_seed(0)
    n = 9
    P = t.rand(n, n, generator=gen, dtype=t.float64)
    P[P < 0.3] = 0.0  # pairs that are no neighbours at all
    P = P + P.T
    P.fill_diagonal_(0.0)
    P = P / P.sum()
    Y = t.randn(n, 2, generator=gen, dtype=t.float64).requires_grad_(True)
    # Brute force, one pair at a time.
    similarity = {(i, j): 1 / (1 + ((Y[i] - Y[j]) ** 2).sum().item()) for i in range(n) for j in range(n) if i != j}
    total = sum(similarity.values())
    expected = sum(P[i, j].item() * math.log(P[i, j].item() / (value / total)) for (i, j), value in similarity.items() if P[i, j] > 0)
    loss = tsne_loss(P, Y)
    assert loss.ndim == 0, f"the loss should be one number, got shape {tuple(loss.shape)}"
    assert abs(loss.item() - expected) < 1e-9, f"expected {expected:.4f}, got {loss.item():.4f}. Is Q divided by the sum over all pairs, without the diagonal?"
    (grad,) = t.autograd.grad(loss, Y)
    assert t.isfinite(grad).all(), "the gradient is nan or infinite: take the diagonal out before the logarithm"
    # The gradient from the t-SNE paper: 4 * sum_j (p_ij - q_ij) (y_i - y_j) / (1 + |y_i - y_j|^2).
    y = Y.detach()
    for i in range(n):
        by_hand = sum(4 * (P[i, j] - similarity[i, j] / total) * (y[i] - y[j]) * similarity[i, j] for j in range(n) if j != i)
        t.testing.assert_close(grad[i], by_hand, msg=lambda m: f"the loss is right but its gradient isn't: {m}")
    print("All tests in `test_tsne_loss` passed!")


def test_fuzzy_memberships(fuzzy_memberships: Callable):
    gen = t.Generator().manual_seed(0)
    for half, d, k in ((25, 3, 8), (15, 6, 5)):
        # Two blobs with very different spreads, so a wrongly shared scale shows.
        blobs = [t.randn(half, d, generator=gen, dtype=t.float64), 0.1 * t.randn(half, d, generator=gen, dtype=t.float64) + 5]
        _check_memberships(fuzzy_memberships, t.cat(blobs), k)
    print("All tests in `test_fuzzy_memberships` passed!")


def _check_memberships(fuzzy_memberships: Callable, X: t.Tensor, k: int):
    from scipy.optimize import brentq

    n = len(X)
    W = fuzzy_memberships(X, k)
    assert W.shape == (n, n), f"Expected shape {(n, n)}, got {tuple(W.shape)}"
    t.testing.assert_close(W, W.T)
    t.testing.assert_close(W.diagonal(), t.zeros(n, dtype=W.dtype))
    assert W.min() >= 0 and W.max() <= 1 + 1e-9, "memberships are strengths between 0 and 1"
    D = t.cdist(X, X)
    D.fill_diagonal_(math.inf)
    nearest = D.argmin(-1)
    assert t.allclose(W[t.arange(n), nearest], t.ones(n, dtype=W.dtype)), (
        "Every point's nearest neighbour should be a member with strength exactly 1 "
        f"(smallest found: {W[t.arange(n), nearest].min():.2e}). Did you divide by a total over the whole graph?"
    )
    # Brute force: per point, find sigma with scipy so the k memberships add up to log2(k).
    directed = np.zeros((n, n))
    for i in range(n):
        order = np.argsort(D[i].numpy())[:k]
        d = D[i].numpy()[order]
        rho = d[0]
        sigma = brentq(lambda s: np.exp(-np.maximum(d - rho, 0) / s).sum() - math.log2(k), 1e-6, 1e6)
        directed[i, order] = np.exp(-np.maximum(d - rho, 0) / sigma)
    expected = directed + directed.T - directed * directed.T
    assert np.allclose(W.numpy(), expected, atol=1e-6), (
        f"With k = {k}, memberships differ from the brute-force version by up to {np.abs(W.numpy() - expected).max():.2e}"
    )


def test_ridge_fit(ridge_fit: Callable):
    from sklearn.linear_model import Ridge

    gen = np.random.default_rng(0)
    n, d = 60, 5
    X = t.tensor(gen.normal(size=(n, d)) * [1, 2, 0.5, 1, 3] + [5, -2, 0, 1, 10])  # features with big offsets
    w_true = X.new_tensor([1.0, -2.0, 0.5, 0.0, 0.3])
    y = X @ w_true + 40.0 + 0.1 * t.tensor(gen.normal(size=n))  # a big intercept, which a penalty must not touch
    for lam in (1e-8, 0.5, 20.0, 1e4):
        w, b = ridge_fit(X, y, lam)
        assert w.shape == (d,), f"w should have shape ({d},), got {tuple(w.shape)}"
        ref = Ridge(alpha=lam, fit_intercept=True).fit(X.numpy(), y.numpy())
        assert np.allclose(w.numpy(), ref.coef_, atol=1e-6, rtol=1e-6), (
            f"lam = {lam:g}: weights differ from scikit-learn's Ridge by up to {np.abs(w.numpy() - ref.coef_).max():.2e}. "
            "Is the intercept left out of the penalty, and are the data centred?"
        )
        assert abs(float(b) - ref.intercept_) < 1e-5 * max(1.0, abs(ref.intercept_)), (
            f"lam = {lam:g}: intercept {float(b):.4f}, but scikit-learn's Ridge gets {ref.intercept_:.4f}"
        )
    # More features than examples: the penalty decides between the many weights that fit.
    X_wide = t.tensor(gen.normal(size=(20, 30)) + 2.0)
    y_wide = X_wide[:, 0] - X_wide[:, 1] - 7.0
    for lam in (0.5, 20.0):
        w, b = ridge_fit(X_wide, y_wide, lam)
        ref = Ridge(alpha=lam).fit(X_wide.numpy(), y_wide.numpy())
        assert w.shape == (30,) and np.allclose(w.numpy(), ref.coef_, atol=1e-6) and abs(float(b) - ref.intercept_) < 1e-5, (
            f"lam = {lam:g} with 20 examples and 30 features: weights or intercept differ from scikit-learn's Ridge"
        )
    # As lam -> 0 the fit is ordinary least squares with an intercept.
    w, b = ridge_fit(X, y, 0.0)
    design = t.cat([X, X.new_ones(n, 1)], dim=1)
    ols = t.linalg.lstsq(design, y[:, None]).solution[:, 0]
    assert t.allclose(w, ols[:d], atol=1e-6) and abs(float(b) - float(ols[d])) < 1e-6, (
        "with lam = 0 the weights and intercept should equal an ordinary least-squares fit"
    )
    # Shrinkage: a larger penalty never makes the weights longer.
    norms = [float(ridge_fit(X, y, lam)[0].norm()) for lam in (0.1, 1.0, 10.0, 100.0)]
    assert all(a >= b_ for a, b_ in zip(norms, norms[1:])), f"weight norms should shrink as lam grows, got {norms}"
    # The intercept of a model that has shrunk every weight to ~0 is the mean of y, not a shrunken mean.
    w, b = ridge_fit(X, y, 1e12)
    assert abs(float(b) - float(y.mean())) < 1e-3, (
        f"with an enormous penalty the weights vanish and the intercept should be the mean of y ({float(y.mean()):.3f}), got {float(b):.3f}"
    )
    print("All tests in `test_ridge_fit` passed!")


def test_bootstrap_ci(bootstrap_ci: Callable):
    mean = lambda a: a.mean(-1)
    # A sample with a known spread: the interval must have positive width and contain the sample mean.
    x = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    lo, hi = bootstrap_ci(x, mean, 2000, 0.05, np.random.default_rng(0))
    assert lo < x.mean() < hi, f"the interval ({lo:.2f}, {hi:.2f}) should contain the sample mean {x.mean():.2f}"
    assert hi - lo > 1.0, (
        f"the interval ({lo:.2f}, {hi:.2f}) is far too narrow for five numbers this spread out. "
        "Is each resample drawn with replacement?"
    )
    assert x.min() <= lo and hi <= x.max(), "a resample's mean can't leave the range of the data"
    # The statistic is whatever the caller passes: a median works the same way.
    lo, hi = bootstrap_ci(x, lambda a: np.median(a, axis=-1), 500, 0.1, np.random.default_rng(1))
    assert x.min() <= lo <= hi <= x.max()
    # With one outlier, the middle 95% of these resampled medians are all zero.
    skewed = np.array([0.0] * 9 + [10.0])
    lo, hi = bootstrap_ci(skewed, lambda a: np.median(a, axis=-1), 2000, 0.05, np.random.default_rng(1))
    assert lo == hi == 0.0, "apply the supplied statistic to each resample, here the median rather than the mean"
    # It uses what it is given: n_boot resamples, the two quantiles that alpha asks for, and the caller's generator.
    many = np.random.default_rng(4).normal(size=30)
    seen = []

    def recording_mean(a):
        rows = np.atleast_2d(a)
        seen.extend(row.mean() for row in rows if not np.array_equal(row, many))  # the sample itself isn't a resample
        return np.asarray(a).mean(-1)

    lo, hi = bootstrap_ci(many, recording_mean, 700, 0.4, np.random.default_rng(3))
    assert len(seen) == 700, f"asked for 700 resamples, but `stat` was applied to {len(seen)}"
    want_lo, want_hi = np.quantile(seen, [0.2, 0.8])
    assert abs(lo - want_lo) < 0.01 and abs(hi - want_hi) < 0.01, (
        f"with alpha = 0.4 the interval runs from the 20% to the 80% quantile of the resampled statistics, ({want_lo:.3f}, {want_hi:.3f}), "
        f"but you returned ({lo:.3f}, {hi:.3f})"
    )
    first, again, other = (bootstrap_ci(many, mean, 300, 0.05, np.random.default_rng(seed)) for seed in (5, 5, 6))
    assert tuple(first) == tuple(again), "the same seed should give the same interval: draw every index from `rng`"
    assert tuple(first) != tuple(other), "another seed should give a slightly different interval: draw the indices from the `rng` you are given"
    # Coverage: on Normal data a 95% interval should contain the true mean about 95% of the time.
    rng = np.random.default_rng(0)
    n_sims, hits = 1500, 0
    for _ in range(n_sims):
        sample = rng.normal(size=100)
        lo, hi = bootstrap_ci(sample, mean, 500, 0.05, rng)
        hits += lo <= 0.0 <= hi
    coverage = hits / n_sims
    assert 0.925 <= coverage <= 0.975, (
        f"a 95% interval should cover the true mean about 95% of the time, but yours covered it {coverage:.1%} of the time "
        f"in {n_sims} simulations. Check alpha / 2 on each side, and that you resample with replacement."
    )
    print("All tests in `test_bootstrap_ci` passed!")


def test_coverage(coverage: Callable):
    constant = np.repeat([[2.0], [5.0], [2.0], [2.0]], 6, axis=1)
    intervals, share = coverage(constant, 2.0, np.random.default_rng(0))
    assert np.shape(intervals) == (4, 2), f"4 studies should give intervals of shape (4, 2), got {np.shape(intervals)}"
    np.testing.assert_allclose(intervals, constant[:, :2], err_msg="a study whose values are all equal has an interval of width 0 at that value")
    assert abs(share - 0.75) < 1e-9, f"3 of these 4 intervals contain 2.0, so the share is 0.75; got {share}"
    samples = np.random.default_rng(1).normal(loc=1.0, size=(300, 40))
    intervals, share = coverage(samples, 1.0, np.random.default_rng(2))
    intervals = np.asarray(intervals)
    means = samples.mean(1)
    assert ((intervals[:, 0] < means) & (means < intervals[:, 1])).all(), "row i of the intervals should belong to row i of the samples"
    width = np.diff(intervals).mean() / (2 * 1.96 * samples.std(1).mean() / np.sqrt(40))
    assert 0.93 < width < 1.07, f"the intervals are {width:.2f} times as wide as 95% intervals for the mean should be"
    exact = np.mean((intervals[:, 0] <= 1.0) & (intervals[:, 1] >= 1.0))
    assert abs(share - exact) < 1e-9, f"{exact:.3f} of your intervals contain the truth, but you returned {share}"
    _, far_off = coverage(samples, 9.0, np.random.default_rng(2))
    assert far_off == 0, f"no interval comes near 9.0, so the share should be 0, got {far_off}"
    print("All tests in `test_coverage` passed!")


def test_permutation_p_value(permutation_p_value: Callable):
    diff = lambda a, b: a.mean() - b.mean()
    tied = np.ones(4)
    p_ties = permutation_p_value(tied, tied, diff, 99, np.random.default_rng(1))
    assert p_ties == 1.0, "every shuffle ties the observed gap here, so all of them count"
    # With this seed none of the 99 sampled splits matches the observed separation.
    x, y = np.arange(12.0) + 100, np.arange(12.0)
    p = permutation_p_value(x, y, diff, 99, np.random.default_rng(0))
    assert p > 0, "a permutation p-value is never exactly 0: count the observed split as one of the permutations (+1)"
    assert abs(p - 1 / 100) < 1e-12, f"none of these 99 shuffles ties or beats the observed gap, so p=0.01, got {p}"
    # Groups of different size and a statistic that isn't the mean. Listing all 56 splits gives p = 26/56 = 0.464.
    few, fewer = np.array([0.0, 0.0, 0.0, 0.0, 100.0]), np.array([2.0, 3.0, 4.0])
    median_gap = lambda a, b: np.median(a) - np.median(b)
    p_median = permutation_p_value(few, fewer, median_gap, 3999, np.random.default_rng(42))
    assert 0.40 < p_median < 0.53, (
        f"groups of 5 and 3 values, difference in medians: p should be about 0.46, got {p_median:.3f}. "
        "Do you use the `stat` you are given, and cut each shuffle at len(x)?"
    )
    p_other = permutation_p_value(few, fewer, median_gap, 3999, np.random.default_rng(43))
    assert p_other != p_median, "another seed should give a slightly different p-value: shuffle with the `rng` you are given"
    # No effect: p-values should be uniform on the grid k / (n_perm + 1); compare the empirical CDF with the grid.
    rng = np.random.default_rng(1)
    n_perm, n_null = 19, 600
    ps = np.array([permutation_p_value(rng.normal(size=8), rng.normal(size=8), diff, n_perm, rng) for _ in range(n_null)])
    assert ps.min() >= 1 / (n_perm + 1) - 1e-12, f"smallest p-value {ps.min():.3f} is below 1/(n_perm + 1) = {1 / (n_perm + 1):.3f}"
    grid = np.arange(1, n_perm + 2) / (n_perm + 1)
    ecdf = np.array([(ps <= g + 1e-12).mean() for g in grid])
    assert np.abs(ecdf - grid).max() < 0.07, (
        f"with no effect the p-values should be uniform, but the largest gap between their CDF and the uniform CDF is "
        f"{np.abs(ecdf - grid).max():.3f}. Is it two-sided (absolute values), and is the +1 in the numerator and the denominator?"
    )
    # The two-sided test treats a large negative gap like a large positive one.
    p_neg = permutation_p_value(y, x, diff, 99, np.random.default_rng(0))
    assert abs(p_neg - p) < 1e-12, "swapping the two groups only flips the sign of the gap, so the p-value should not change"
    print("All tests in `test_permutation_p_value` passed!")
