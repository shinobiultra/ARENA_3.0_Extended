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
    mixing = t.randn(d, d, generator=gen)
    # A big offset: PCA must centre the data, or its first direction is just "towards the mean".
    return t.randn(n, d, generator=gen, dtype=t.float64) @ mixing.double() + t.tensor([10.0, -5.0, 3.0, 8.0][:d])


def test_pca_svd(pca_svd: Callable):
    from sklearn.decomposition import PCA

    X = _correlated()
    n, d = X.shape
    k = 3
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
    _, all_ratios, _ = pca_svd(X, d)
    assert abs(all_ratios.sum().item() - 1) < 1e-8, f"with k = d the ratios must sum to 1, got {all_ratios.sum():.6f}"
    assert (all_ratios[:-1] >= all_ratios[1:]).all(), "components should come in decreasing order of variance"
    print("All tests in `test_pca_svd` passed!")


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


def test_fuzzy_memberships(fuzzy_memberships: Callable):
    from scipy.optimize import brentq

    gen = t.Generator().manual_seed(0)
    # Two blobs with very different spreads, so a wrongly shared scale shows.
    X = t.cat([t.randn(25, 3, generator=gen, dtype=t.float64), 0.1 * t.randn(25, 3, generator=gen, dtype=t.float64) + 5])
    n, k = len(X), 8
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
        f"Memberships differ from the brute-force version by up to {np.abs(W.numpy() - expected).max():.2e}"
    )
    print("All tests in `test_fuzzy_memberships` passed!")
