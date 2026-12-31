"""Tests for [19.3] Proving and Improving the PRH with JEPAs. Each `test_xxx(student_fn)` checks a function against an independent oracle.

Oracles: plain loops, `scipy.linalg.eigh(L, D)` (the generalised eigenproblem of the graph Laplacian, which never forms
D^{-1/2}) and `scipy.linalg.orthogonal_procrustes` on sqrt(p)-scaled matrices. Nothing here imports the solutions.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg
import torch as t
from torch import Tensor

from chapter19_platonic_representation_hypothesis.exercises.part3_prh_with_jepas import utils


def _random_kernel(n: int, seed: int) -> Tensor:
    """A dense random world with a non-uniform marginal."""
    g = utils.make_generator(seed)
    A = t.rand(n, n, generator=g, dtype=t.float64) ** 2 + 0.01
    A = (A + A.T) / 2
    return A / A.sum()


def _random_rotation(k: int, seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((k, k)))
    return q * np.sign(np.diag(r))


def _oracle_embedding(Pi: Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top non-constant eigenvectors by the generalised problem (D - Pi) h = lambda D h, with h^T D h = I; mu = 1 - lambda."""
    P = Pi.numpy()
    D = np.diag(P.sum(1))
    lam, H = scipy.linalg.eigh(D - P, D)  # ascending lambda; H^T D H = I
    return H[:, 1 : k + 1], 1.0 - lam  # column 0 is the constant mode (lambda = 0)


def _oracle_misalignment(Phi1: np.ndarray, Phi2: np.ndarray, p: np.ndarray) -> float:
    w = np.sqrt(p)[:, None]
    R, _ = scipy.linalg.orthogonal_procrustes(w * Phi2, w * Phi1)  # minimises |w Phi2 R - w Phi1|
    return float(np.sqrt((p * ((Phi2 @ R - Phi1) ** 2).sum(1)).sum()))


def _oracle_bound(Pi1: Tensor, Pi2: Tensor, k: int) -> float:
    """Eq. 3's right-hand side, in numpy: the eigengap is read off Pi2's own kernel."""
    p = Pi1.numpy().sum(1)
    scale = 1 / np.sqrt(p)
    K1, K2 = Pi1.numpy() * scale[:, None] * scale[None, :], Pi2.numpy() * scale[:, None] * scale[None, :]
    mu2 = np.sort(np.linalg.eigvalsh(K2))[::-1]
    delta = mu2[k] - mu2[k + 1]
    diff = K1 - K2
    return float(2 * np.sqrt(2) / delta * min(np.sqrt(k) * np.linalg.norm(diff, 2), np.linalg.norm(diff)))


def test_validate_positive_kernel(student_fn):
    Pi = _random_kernel(7, 0)
    p = student_fn(Pi)
    assert p.shape == (7,) and t.allclose(p, Pi.sum(1)), "should return the marginal p = the row sums of Pi"
    assert t.allclose(student_fn(utils.ring_world(0.5)), t.full((24,), 1 / 24, dtype=t.float64))
    # Respect the default mass tolerance as well as an explicit override.
    near = Pi * (1 + 1e-6)
    assert t.allclose(student_fn(near, atol=1e-5), near.sum(1)), "Use the supplied tolerance and return the actual row sums."
    bad = {
        "off by 1e-6 in total mass (default atol is 1e-8)": near,
        "asymmetric": Pi + 2e-4 * (t.triu(t.ones(7, 7, dtype=t.float64), 1) - t.tril(t.ones(7, 7, dtype=t.float64), -1)),  # total mass stays 1
        "not summing to one": Pi * 1.01,
    }
    neg = Pi.clone()
    neg[0, 1] -= 0.02
    neg[1, 0] -= 0.02
    neg[2, 2] += 0.04  # still symmetric and sums to 1, but entry (0, 1) is negative
    bad["negative entry"] = neg
    unused = Pi.clone()
    unused[3, :] = 0.0
    unused[:, 3] = 0.0
    bad["a state with zero marginal"] = unused / unused.sum()
    bad["not square"] = Pi[:, :6]
    nonfinite = Pi.clone()
    nonfinite[0, 0] = float("nan")
    bad["non-finite"] = nonfinite
    for name, matrix in bad.items():
        try:
            student_fn(matrix)
        except ValueError:
            continue
        raise AssertionError(f"a kernel that is {name} should raise ValueError")
    print("All tests in `test_validate_positive_kernel` passed!")


def test_normalized_pair_operator(student_fn):
    Pi = _random_kernel(9, 1)
    K = student_fn(Pi)
    P = Pi.numpy()
    expected = np.array([[P[i, j] / np.sqrt(P[i].sum() * P[j].sum()) for j in range(9)] for i in range(9)])
    assert K.shape == (9, 9) and np.allclose(K.numpy(), expected, atol=1e-12), "K[i, j] should be Pi[i, j] / sqrt(p_i p_j)"
    assert t.allclose(K, K.T), "K should be symmetric"
    p = Pi.sum(1)
    assert t.allclose(K @ t.sqrt(p), t.sqrt(p), atol=1e-12), "sqrt(p) should be an eigenvector with eigenvalue 1"
    mu = t.linalg.eigvalsh(K)
    assert abs(float(mu[-1]) - 1) < 1e-12 and float(mu[0]) >= -1 - 1e-12, "the spectrum should lie in [-1, 1], top eigenvalue 1"
    try:
        student_fn(2 * Pi)
    except ValueError:
        pass
    else:
        raise AssertionError("Normalisation can hide invalid total mass. Validate the pair table first.")
    uniform = t.full((2, 2), 0.25, dtype=t.float32)
    assert student_fn(uniform).dtype == t.float64, "Even a float32 input should give a float64 operator."
    print("All tests in `test_normalized_pair_operator` passed!")


def test_spectral_embedding(student_fn):
    for n, k, seed in [(8, 1, 2), (12, 3, 3), (24, 2, 4)]:
        Pi = _random_kernel(n, seed)
        p = Pi.sum(1)
        Phi, mu = student_fn(Pi, k)
        assert tuple(Phi.shape) == (n, k), f"Phi should be [{n}, {k}], got {tuple(Phi.shape)}"
        assert t.allclose((p[:, None] * Phi).sum(0), t.zeros(k, dtype=t.float64), atol=1e-10), (
            "E_p[Phi] should be 0: the constant mode must be dropped"
        )
        assert t.allclose(Phi.T @ (p[:, None] * Phi), t.eye(k, dtype=t.float64), atol=1e-10), "E_p[Phi Phi^T] should be the identity"
        H, mu_oracle = _oracle_embedding(Pi, k)
        assert tuple(mu.shape) == (n,) and np.allclose(mu.numpy(), mu_oracle, atol=1e-10), (
            "the returned eigenvalues should start mu_0 = 1, mu_1, ... (descending, constant mode included)"
        )
        # Match eigenpairs without pinning a basis at repeated eigenvalues.
        assert t.allclose(Pi @ Phi, p[:, None] * Phi * mu[1 : k + 1], atol=1e-10, rtol=1e-8), (
            "Column j must belong to mu[j+1]. If you reverse the eigenvalues, reverse the eigenvector columns too."
        )
        peaks = Phi.abs().argmax(dim=0)
        assert (Phi[peaks, t.arange(k)] > 0).all(), "Fix the sign of each column using its largest absolute entry."
        # same subspace and same geometry: after the best rotation the two embeddings coincide
        assert _oracle_misalignment(Phi.numpy(), H, p.numpy()) < 1e-8, "Phi spans a different subspace from the brute-force one"
    # A two-state walk with off-diagonal mass b has second eigenvalue 1 - 4b.
    weak = t.tensor([[0.5 - 1e-10, 1e-10], [1e-10, 0.5 - 1e-10]], dtype=t.float64)
    for matrix, k_bad in [(Pi, 0), (Pi, len(Pi)), (t.eye(4, dtype=t.float64) / 4, 1), (weak, 1)]:
        try:
            student_fn(matrix, k_bad)
        except ValueError:
            continue
        raise AssertionError("Reject invalid dimensions and graphs whose second eigenvalue lies within 1e-9 of 1.")
    resolved = t.tensor([[0.5 - 1e-8, 1e-8], [1e-8, 0.5 - 1e-8]], dtype=t.float64)
    student_fn(resolved, 1)
    # A world with a known answer: two groups joined weakly give a +-1 split as the first mode.
    Pi = utils.ring_world(utils.WIDE_TILT)
    Phi, mu = student_fn(Pi, 1)
    g = utils.group_of_state()
    side = (g >= 2).double()  # the AB | CD split
    assert abs(float(t.corrcoef(t.stack([Phi[:, 0], side]))[0, 1])) > 0.999, "the wide town's first direction should be AB | CD"
    assert abs(float(mu[1] - mu[2]) - 0.6 / 6.5) < 1e-6, "the eigengap of the wide town should be 0.092"
    # A tie at the cut is allowed: the observer then gets one of the many best answers.
    tied = utils.ring_world(utils.TIED_TILT)
    try:
        Phi, _ = student_fn(tied, 1)
    except ValueError as error:
        raise AssertionError("Don't reject a tie mu_k = mu_(k+1). The embedding still exists, it just isn't unique.") from error
    p = tied.sum(1)
    assert t.allclose(tied @ Phi, p[:, None] * Phi * (4.7 / 6.5), atol=1e-10), "in the tied town any mixture of the two splits is a correct answer"
    print("All tests in `test_spectral_embedding` passed!")


def test_weighted_procrustes(student_fn):
    n, k = 15, 3
    Pi = _random_kernel(n, 5)
    p = Pi.sum(1)
    g = utils.make_generator(6)
    Phi2 = t.randn(n, k, generator=g, dtype=t.float64)
    Q0 = t.from_numpy(_random_rotation(k, 7))
    # an exact rotation is recovered: Phi1(z) = Q0 Phi2(z), i.e. rows Phi2 @ Q0^T. The same with one coordinate mirrored
    mirror = t.diag(t.tensor([1.0, 1.0, -1.0], dtype=t.float64))
    for true_Q in (Q0, Q0 @ mirror):
        Q = student_fn(Phi2 @ true_Q.T, Phi2, p)
        assert tuple(Q.shape) == (k, k) and t.allclose(Q @ Q.T, t.eye(k, dtype=t.float64), atol=1e-10), "Q should be a k x k orthogonal matrix"
        assert t.allclose(Q, true_Q, atol=1e-9), (
            "an exact Phi1 = Q0 Phi2 should be recovered, also if Q0 contains a reflection. Don't force the determinant to be +1"
        )
    # a noisy pair: the optimum matches scipy on sqrt(p)-scaled matrices and beats random rotations and the identity
    Phi1 = Phi2 @ Q0.T + 0.3 * t.randn(n, k, generator=g, dtype=t.float64)
    Q = student_fn(Phi1, Phi2, p)

    def err(Qm):
        return float((p * ((Phi1 - Phi2 @ Qm.T) ** 2).sum(1)).sum())

    w = np.sqrt(p.numpy())[:, None]
    R, _ = scipy.linalg.orthogonal_procrustes(w * Phi2.numpy(), w * Phi1.numpy())
    assert abs(err(Q) - err(t.from_numpy(R.T))) < 1e-10, "the weighted error should match scipy's optimum on sqrt(p)-scaled matrices"
    for seed in range(20):
        assert err(Q) <= err(t.from_numpy(_random_rotation(k, 100 + seed))) + 1e-12, "a random rotation did better"
    assert err(Q) <= err(t.eye(k, dtype=t.float64)) + 1e-12
    # the weights matter: with a very non-uniform p the weighted and unweighted optima differ
    heavy = t.full((n,), 1e-3, dtype=t.float64)
    heavy[:3] = 1.0
    heavy /= heavy.sum()
    Qw = student_fn(Phi1, Phi2, heavy)
    R, _ = scipy.linalg.orthogonal_procrustes(np.sqrt(heavy.numpy())[:, None] * Phi2.numpy(), np.sqrt(heavy.numpy())[:, None] * Phi1.numpy())
    assert np.allclose(Qw.numpy(), R.T, atol=1e-8), "Q should minimise the p-weighted error, not the plain error"
    print("All tests in `test_weighted_procrustes` passed!")


def test_population_prediction_loss(student_fn):
    n, k = 10, 2
    Pi = _random_kernel(n, 8)
    g = utils.make_generator(9)
    F, G = (t.randn(n, k, generator=g, dtype=t.float64) for _ in range(2))
    expected = sum(float(Pi[i, j]) * float(((F[i] - G[j]) ** 2).sum()) for i in range(n) for j in range(n))
    assert abs(float(student_fn(F, G, Pi)) - expected) < 1e-10, "the loss is sum_{z,z'} Pi[z,z'] |Phi1(z) - Phi2(z')|^2"
    # The numerical value alone does not ensure the loss will train the observers.
    X = F.clone().requires_grad_()
    loss = student_fn(X, X, Pi)
    assert isinstance(loss, Tensor) and loss.ndim == 0 and loss.requires_grad, (
        "Return a scalar tensor with its computation graph intact. A Python float cannot train an observer."
    )
    grad = t.autograd.grad(loss, X, allow_unused=True)[0]
    expected_grad = 4 * (Pi.sum(1, keepdim=True) * X - Pi @ X)
    assert grad is not None and t.allclose(grad, expected_grad, atol=1e-9), (
        "The same table appears in both slots. Keep gradients through both when computing the pair loss."
    )
    Q = t.from_numpy(_random_rotation(k, 10))
    assert abs(float(student_fn(F @ Q.T, G @ Q.T, Pi)) - expected) < 1e-10, "rotating both embeddings together changes nothing"
    zero = t.zeros(n, k, dtype=t.float64)
    assert abs(float(student_fn(zero + 3.0, zero + 3.0, Pi))) < 1e-12, "a constant embedding has zero loss (no anti-collapse term)"
    # the minimum over whitened embeddings is 2 * sum_i (1 - mu_i); the brute-force generalised eigenvectors attain it
    H, mu = _oracle_embedding(Pi, k)
    Ht = t.from_numpy(H)
    assert abs(float(student_fn(Ht, Ht, Pi)) - 2 * (1 - mu[1 : k + 1]).sum()) < 1e-10
    p = Pi.sum(1)
    for seed in range(30):  # no other whitened embedding does better
        A = t.randn(n, k, generator=utils.make_generator(200 + seed), dtype=t.float64)
        A = A - (p[:, None] * A).sum(0)  # E_p A = 0
        C = A.T @ (p[:, None] * A)
        L = t.linalg.cholesky(C)
        A = A @ t.linalg.inv(L).T  # whiten so that E_p A A^T = I
        assert float(student_fn(A, A, Pi)) >= float(student_fn(Ht, Ht, Pi)) - 1e-10, "a whitened embedding beat the spectral one"
    print("All tests in `test_population_prediction_loss` passed!")


def test_misalignment_and_bound(student_fn):
    # identical positives: misalignment 0, bound 0 (the kernels agree)
    Pi = utils.ring_world(utils.WIDE_TILT)
    err, bound = student_fn(Pi, Pi, 1)
    assert err < 1e-8 and bound < 1e-8, f"identical worlds should give (0, 0), got ({err:.3g}, {bound:.3g})"
    # two worlds with different eigengaps: the gap must come from the SECOND kernel
    for A, B in [(utils.ring_world(0.5), utils.ring_world(0.05)), (utils.ring_world(0.05), utils.ring_world(0.5))]:
        err, bound = student_fn(A, B, 1)
        assert abs(bound - _oracle_bound(A, B, 1)) < 1e-8 * max(1.0, bound), (
            f"bound {bound:.5f}, expected {_oracle_bound(A, B, 1):.5f}: delta is the eigengap mu_k - mu_(k+1) of K_2 (mu_0 = 1), not K_1"
        )
    # non-uniform marginals, several k: misalignment is p-weighted and matches the brute-force oracle; the bound holds
    for seed in range(12):
        Pi1, Pi2, k = utils.random_world_pair(utils.make_generator(seed))
        err, bound = student_fn(Pi1, Pi2, k)
        p = Pi1.sum(1).numpy()
        H1, _ = _oracle_embedding(Pi1, k)
        H2, _ = _oracle_embedding(Pi2, k)
        assert abs(err - _oracle_misalignment(H1, H2, p)) < 1e-8, f"misalignment off in random world {seed} (k={k}): is it p-weighted?"
        assert abs(bound - _oracle_bound(Pi1, Pi2, k)) < 1e-8 * max(1.0, bound), f"bound off in random world {seed} (k={k})"
        assert err <= bound, "Eq. 3 should hold"
    # relabelling the states changes nothing
    Pi1, Pi2, k = utils.random_world_pair(utils.make_generator(3))
    perm = t.randperm(Pi1.shape[0], generator=utils.make_generator(4))
    a, b = student_fn(Pi1, Pi2, k), student_fn(Pi1[perm][:, perm], Pi2[perm][:, perm], k)
    assert abs(a[0] - b[0]) < 1e-8 and abs(a[1] - b[1]) < 1e-8, "a relabelling of the states should not change either number"
    # no shared marginal, no bound
    skew = Pi1.clone()
    skew[0, :] *= 1.5
    skew[:, 0] = skew[0, :]
    skew /= skew.sum()
    try:
        student_fn(Pi1, skew, k)
    except ValueError:
        pass
    else:
        raise AssertionError("kernels with different marginals are outside Eq. 3: raise ValueError")
    # Same total mass, tiny absolute differences, but the first state's probability changes ninefold.
    def rare_state(r):
        c = (1 - 1.2 * r) / 4
        return t.tensor([[0.8 * r, 0.1 * r, 0.1 * r], [0.1 * r, c, c], [0.1 * r, c, c]], dtype=t.float64)

    rare, rarer = rare_state(9e-10), rare_state(1e-10)
    err, bound = student_fn(rare, rare, 1)
    assert abs(err) < 1e-8 and abs(bound) < 1e-8, "Tiny positive marginals are allowed when they agree."
    for A, B in ((rare, rarer), (rarer, rare)):
        try:
            student_fn(A, B, 1)
        except ValueError:
            continue
        raise AssertionError("A rare state's probability changed ninefold. Use a relative tolerance with no absolute floor.")
    # tied eigengap: no finite bound
    tied = utils.ring_world(utils.TIED_TILT)
    err, bound = student_fn(utils.ring_world(0.5), tied, 1)
    assert bound == float("inf"), "when K_2 has a tie at the cut (delta = 0), no bound applies: return inf"
    for tilt in (1e-6, 1e-8):
        small_gap = utils.ring_world(tilt)
        _, bound = student_fn(Pi, small_gap, 1)
        assert np.isclose(float(bound), _oracle_bound(Pi, small_gap, 1), rtol=1e-4), (
            f"A gap near {0.37 * tilt:.0e} still gives a finite bound. Use 1e-12 for a tie at the cut."
        )
    err, bound = student_fn(tied, Pi, 1)
    assert np.isfinite(bound) and abs(bound - _oracle_bound(tied, Pi, 1)) < 1e-8, (
        "A tie in the FIRST kernel is allowed. Check only the second kernel's gap when deciding to return infinity."
    )
    for A, B, k_bad in [(Pi, Pi, 0), (Pi, Pi, len(Pi) - 1), (Pi, _random_kernel(9, 5), 1)]:
        try:
            student_fn(A, B, k_bad)
        except ValueError:
            continue
        raise AssertionError("Check both state counts and leave one non-constant mode below the cut.")
    print("All tests in `test_misalignment_and_bound` passed!")


def test_bound_on_random_worlds(student_fn, n_worlds: int = 300, max_ratio: float = 0.5):
    """Eq. 3 on random worlds: misalignment never exceeds the bound (S02 reports at most about 18% of it)."""
    ratios = []
    for seed in range(n_worlds):
        Pi1, Pi2, k = utils.random_world_pair(utils.make_generator(10_000 + seed))
        err, bound = student_fn(Pi1, Pi2, k)
        assert err <= bound, f"world {seed}: misalignment {err:.4f} exceeds the bound {bound:.4f}"
        ratios.append(err / bound)
    assert max(ratios) < max_ratio, f"largest ratio {max(ratios):.3f}: the bound should be far from tight on random worlds"
    print(f"All tests in `test_bound_on_random_worlds` passed! (largest misalignment / bound = {max(ratios):.3f})")


def test_misalignment(student_fn):
    n, k = 15, 3
    p = _random_kernel(n, 5).sum(1)
    g = utils.make_generator(6)
    Phi2 = t.randn(n, k, generator=g, dtype=t.float64)
    Q0 = t.from_numpy(_random_rotation(k, 7))
    assert student_fn(Phi2 @ Q0.T, Phi2, p) < 1e-7, "an exact rotation should leave no error"
    Phi1 = Phi2 @ Q0.T + 0.3 * t.randn(n, k, generator=g, dtype=t.float64)
    heavy = t.full((n,), 1e-3, dtype=t.float64)
    heavy[:3] = 1.0
    for weights in (p, heavy / heavy.sum()):
        want = _oracle_misalignment(Phi1.numpy(), Phi2.numpy(), weights.numpy())
        got = float(student_fn(Phi1, Phi2, weights))
        assert abs(got - want) < 1e-8, (
            f"error {got:.5f}, expected {want:.5f}: fit Q with the weights, sum the squared differences over the coordinates, weight the houses by p, then take the root"
        )
    # one number per house: opposite signs are the same observer, and two uncorrelated splits are as far apart as possible
    splits = utils.two_splits()
    uniform = t.full((24,), 1 / 24, dtype=t.float64)
    assert student_fn(splits[:, :1], -splits[:, :1], uniform) < 1e-7, "for k = 1 the rotation is a sign"
    assert abs(float(student_fn(splits[:, :1], splits[:, 1:], uniform)) - 2**0.5) < 1e-9
    print("All tests in `test_misalignment` passed!")


def test_needle(student_fn):
    splits = utils.two_splits()
    uniform = t.full((24,), 1 / 24, dtype=t.float64)
    for degrees in (0.0, 30.0, 80.0, -35.0):
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        Phi = c * splits[:, :1] + s * splits[:, 1:]
        for sign in (1, -1):
            out = student_fn(sign * Phi, splits, uniform)
            assert tuple(out.shape) == (2,), f"return one tensor of shape [2], got {tuple(out.shape)}"
            assert np.allclose(out.numpy(), [c, s], atol=1e-9), (
                f"a mixture at {degrees} degrees should give ({c:.3f}, {s:.3f}), also with all signs flipped; got {out.tolist()}"
            )
    # a vertical needle may point up or down, but it must not vanish
    out = student_fn(splits[:, 1:], splits, uniform)
    assert abs(float(out[0])) < 1e-9 and abs(abs(float(out[1])) - 1) < 1e-9, (
        f"the pure BC | DA observer has the needle (0, 1) or (0, -1), got {out.tolist()}. `sign(0)` is 0: use a comparison for the flip"
    )
    # an embedding that also follows something else has a shorter needle; houses with more weight count more
    p = _random_kernel(24, 31).sum(1)
    Phi = t.randn(24, 1, generator=utils.make_generator(32), dtype=t.float64)
    want = np.array([sum(float(p[z] * Phi[z, 0] * splits[z, j]) for z in range(24)) for j in range(2)])
    want = want if want[0] >= 0 else -want
    assert np.allclose(student_fn(Phi, splits, p).numpy(), want, atol=1e-9), "weight every house by p, don't rescale the needle to length 1"
    print("All tests in `test_needle` passed!")


def _random_group_table(seed: int) -> Tensor:
    """A symmetric `[4, 4]` table of shares in which every group has marginal 1/4."""
    W = t.rand(4, 4, generator=utils.make_generator(seed), dtype=t.float64) + 0.05
    return utils.fit_marginal(W + W.T, t.full((4,), 0.25, dtype=t.float64))


def test_count_arrow(student_fn):
    s = utils.two_splits()[[0, 6, 12, 18]].numpy()  # the two splits, one row per group
    for seed in range(20):
        G = _random_group_table(seed)
        M = [[sum(float(G[g, h]) * s[g, i] * s[h, j] for g in range(4) for h in range(4)) for j in range(2)] for i in range(2)]
        want = [(M[0][0] - M[1][1]) / 2, M[0][1]]
        got = student_fn(G)
        assert tuple(got.shape) == (2,), "return the tensor [x, y]"
        assert abs(float(got[0]) - want[0]) < 1e-9, f"x = {float(got[0]):.4f}, expected (M11 - M22) / 2 = {want[0]:.4f}. The share AB counts both orders"
        flipped = abs(float(got[1]) + want[1]) < 1e-9
        hint = "Only the sign is wrong: is s1 s2 equal to +1 for the houses of A, or for those of B?" if flipped else "Don't forget the pairs inside the groups"
        assert abs(float(got[1]) - want[1]) < 1e-9, f"y = {float(got[1]):.4f}, expected M12 = {want[1]:.4f}. {hint}"
    for tilt in (0.25, 0.01, 0.0):  # the arrow of a true town is half the eigengap long
        gap = 24 * utils.NEIGHBOUR * tilt / 6.5
        assert np.allclose(student_fn(utils.group_shares(utils.ring_world(tilt))).numpy(), [gap / 2, 0], atol=1e-12)
    print("All tests in `test_count_arrow` passed!")


def test_needle_angle(student_fn):
    for x, y, want in [(1, 0, 0), (0, 1, 45), (0, -1, -45), (1, 1, 22.5), (1, -1, -22.5), (-1, 1, 67.5), (-1, -1, -67.5)]:
        for scale in (1.0, 1e-6):  # only the direction matters
            got = float(student_fn(scale * t.tensor([x, y], dtype=t.float64)))
            assert abs(got - want) < 1e-6, f"arrow ({x}, {y}) times {scale}: expected {want} degrees, got {got:.2f}. The arrow can point into all four quadrants"
    assert abs(abs(float(student_fn(t.tensor([-1.0, 0.0], dtype=t.float64)))) - 90) < 1e-6, "an arrow to the left is the pure BC | DA needle"
    # the best mixture, found by trying out many angles
    grid = np.radians(np.linspace(-90, 90, 36001))
    for seed in range(5):
        x, y = np.random.default_rng(seed).standard_normal(2)
        best = np.degrees(grid[np.argmax(x * np.cos(2 * grid) + y * np.sin(2 * grid))])
        difference = float(student_fn(t.tensor([x, y], dtype=t.float64))) - best
        assert abs((difference + 90) % 180 - 90) < 0.02, "the needle should have the highest score of all mixtures"
    print("All tests in `test_needle_angle` passed!")


def _random_operator_and_axes(seed: int, n: int = 11) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Three symmetric operators with one constant direction (eigenvalue 1), and two orthonormal axes at a right angle to it."""
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(np.concatenate([np.ones((n, 1)), rng.standard_normal((n, n - 1))], axis=1))
    operators = []
    for _ in range(3):
        A = rng.standard_normal((n - 1, n - 1)) * 0.05  # small enough that the constant direction keeps the largest eigenvalue after any patch
        inner = A + A.T + np.diag(np.linspace(0.5, -0.3, n - 1))
        operators.append(t.from_numpy(basis[:, :1] @ basis[:, :1].T + basis[:, 1:] @ inner @ basis[:, 1:].T))
    return (*operators, t.from_numpy(basis[:, 1:3]))


def _oracle_patch(K_to: np.ndarray, K_from: np.ndarray, axes: np.ndarray) -> np.ndarray:
    projector = axes @ axes.T
    return K_to - projector @ K_to @ projector + projector @ K_from @ projector


def _oracle_direction_error(K1: np.ndarray, K2: np.ndarray) -> float:
    u, w = (np.linalg.eigh(K)[1][:, -2] for K in (K1, K2))
    return float(min(np.linalg.norm(u - w), np.linalg.norm(u + w)))


def test_patch_block(student_fn):
    for seed in range(4):
        K1, K2, _, axes = _random_operator_and_axes(seed)
        before = K1.clone(), K2.clone()
        got = student_fn(K1, K2, axes)
        assert t.equal(K1, before[0]) and t.equal(K2, before[1]), "return a new matrix and leave the inputs alone"
        assert t.allclose(axes.T @ got @ axes, axes.T @ K2 @ axes, atol=1e-10), "the 2 x 2 block along the axes should be the one of K_from"
        assert np.allclose(got.numpy(), _oracle_patch(K1.numpy(), K2.numpy(), axes.numpy()), atol=1e-10), "everything outside the block should stay as in K_to"
    print("All tests in `test_patch_block` passed!")


def test_patching_errors(student_fn):
    hints = {
        "no patch": "compare observer 1 with observer 2 as they are",
        "block": "put observer 2's block into observer 1",
        "wrong donor": "put the third observer's block into observer 1, and still compare with observer 2",
        "everything else": "observer 1 keeps only its own block. Start from the other table",
    }
    for seed in range(4):
        K1, K2, K3, axes = _random_operator_and_axes(10 + seed)
        got = student_fn(K1, K2, K3, axes)
        assert isinstance(got, dict) and got.keys() == hints.keys(), f"return the four errors under {list(hints)}"
        A, B, C, V = K1.numpy(), K2.numpy(), K3.numpy(), axes.numpy()
        want = {
            "no patch": _oracle_direction_error(A, B),
            "block": _oracle_direction_error(_oracle_patch(A, B, V), B),
            "wrong donor": _oracle_direction_error(_oracle_patch(A, C, V), B),
            "everything else": _oracle_direction_error(_oracle_patch(B, A, V), B),
        }
        for name, value in want.items():
            assert abs(float(got[name]) - value) < 1e-6, f"`{name}` is {float(got[name]):.4f}, expected {value:.4f}: {hints[name]}"
    print("All tests in `test_patching_errors` passed!")


def test_worst_change(student_fn, min_share: float = 0.95):
    for name, tilt in (("wide", utils.WIDE_TILT), ("narrow", utils.NARROW_TILT)):
        Pi = utils.ring_world(tilt)
        changed = student_fn(Pi.clone())
        assert changed.shape == Pi.shape and t.isfinite(changed).all(), "return a table of the same shape"
        assert float(changed.min()) >= 0, f"{name} town: a share of pairs can't be negative (smallest entry {float(changed.min()):.2e})"
        assert t.allclose(changed, changed.T, atol=1e-12, rtol=0), "the table should stay symmetric"
        assert t.allclose(changed.sum(1), Pi.sum(1), atol=0, rtol=1e-12), "every house should keep its marginal: each row of the change has to sum to 0"
        p = Pi.sum(1).numpy()
        error = _oracle_misalignment(_oracle_embedding(changed, 1)[0], _oracle_embedding(Pi, 1)[0], p)
        bound = _oracle_bound(changed, Pi, 1)
        assert bound > 1e-9, "the table hasn't changed"
        assert error / bound >= min_share, f"{name} town: error {error:.3f} is only {100 * error / bound:.0f}% of the bound {bound:.3f}"
        assert error <= bound * (1 + 1e-9)
    print("All tests in `test_worst_change` passed!")


def _transport_setup(seed: int = 0, n: int = 30, k: int = 3, sigma: float = 0.2, n_anchors: int = 8):
    """Two observers of one world; the target's embedding is rotated so that the map is not the identity."""
    Pi1, Pi2 = utils.edit_world_pair(seed, n, sigma)
    H1, _ = _oracle_embedding(Pi1, k)
    H2, _ = _oracle_embedding(Pi2, k)
    g = utils.make_generator(seed + 1)
    Phi_src = t.from_numpy(H1)
    Phi_tgt = t.from_numpy(H2) @ utils.random_rotation(k, g)
    anchors = t.randperm(n, generator=g)[:n_anchors]
    return Pi1.sum(1), Phi_src, Phi_tgt, anchors, g


def test_transport_edit(student_fn):
    p, Phi_src, Phi_tgt, anchors, _ = _transport_setup(0, sigma=0.2)
    start, goal = utils.edit_pairs(len(p), anchors)
    edit_src = Phi_src[goal] - Phi_src[start]
    out = student_fn(Phi_src, Phi_tgt, anchors, edit_src, p)
    assert out.shape == edit_src.shape, f"one transported edit per source edit, expected {tuple(edit_src.shape)}, got {tuple(out.shape)}"
    # independent oracle: scipy Procrustes on the anchors, rows scaled by sqrt(p)
    w = np.sqrt(p[anchors].numpy())[:, None]
    R, _ = scipy.linalg.orthogonal_procrustes(w * Phi_src[anchors].numpy(), w * Phi_tgt[anchors].numpy())
    assert np.allclose(out.numpy(), edit_src.numpy() @ R, atol=1e-8), (
        "the edit should be carried through the p-weighted Procrustes map fitted on the anchor states only"
    )
    one = student_fn(Phi_src, Phi_tgt, anchors, edit_src[0], p)
    assert one.shape == edit_src[0].shape and t.allclose(one, out[0]), "a single edit vector `[k]` should work too"
    # an exact rotated copy: the edit becomes Q0 @ edit and the map is recovered from the anchors alone
    Q0 = utils.random_rotation(3, utils.make_generator(5))
    exact = student_fn(Phi_src, Phi_src @ Q0.T, anchors, edit_src, p)
    assert t.allclose(exact, edit_src @ Q0.T, atol=1e-9), "for an exact rotated copy the edit should be rotated by the same Q"
    try:
        student_fn(Phi_src, Phi_tgt, anchors[:2], edit_src, p)
    except ValueError:
        pass
    else:
        raise AssertionError("fewer anchors than dimensions k cannot fix a rotation: raise ValueError")
    print("All tests in `test_transport_edit` passed!")


def _check_euclidean(student_fn):
    # From the origin, (1, 1) is nearer than (1.5, 0) in L2, but farther in L1.
    table = t.tensor([[10.0, 10.0], [1.0, 1.0], [1.5, 0.0]], dtype=t.float64)
    assert student_fn(table, t.tensor([0]), t.tensor([1]), -table[:1]) == 1, (
        "Use Euclidean distance. From the origin, (1, 1) is sqrt(2) away and (1.5, 0) is 1.5 away."
    )


def test_edit_landing_accuracy(student_fn):
    _check_euclidean(student_fn)
    n, k = 12, 2
    Phi = t.randn(n, k, generator=utils.make_generator(0), dtype=t.float64)
    start, goal = utils.edit_pairs(n, t.tensor([0]))
    exact = Phi[goal] - Phi[start]
    assert student_fn(Phi, start, goal, exact) == 1.0, "the exact edit lands on the goal state"
    assert student_fn(Phi, start, goal, t.zeros_like(exact)) < 0.2, "no edit leaves the embedding at its start state, not the goal"
    wrong = student_fn(Phi, start, goal, exact + 100.0)
    assert wrong < 0.2, "far from every state it lands on the nearest state, which is rarely the goal"
    half = exact.clone()
    half[: len(half) // 2] = 0.0
    assert abs(student_fn(Phi, start, goal, half) - 0.5) < 1e-6, "accuracy is the fraction of edits whose nearest state is the goal"
    # Both edits miss their exact goals. Only the first lands nearest its goal.
    table = t.tensor([[0.0], [1.0], [1.4], [3.0]], dtype=t.float64)
    edits = t.tensor([[0.9], [1.3]], dtype=t.float64)
    score = student_fn(table, t.tensor([0, 0]), t.tensor([1, 1]), edits)
    assert abs(float(score) - 0.5) < 1e-6, (
        "Score against all target rows. The edit to 0.9 lands nearest 1.0, but the edit to 1.3 lands nearest 1.4."
    )
    print("All tests in `test_edit_landing_accuracy` passed!")


def test_edit_transport_controls(transport_fn, accuracy_fn):
    """The real map beats the shuffled-anchor and random-edit controls, with the margins the lesson shows."""
    _check_euclidean(accuracy_fn)
    real, shuffled, rand = [], [], []
    for seed in range(8):
        p, Phi_src, Phi_tgt, anchors, g = _transport_setup(seed, sigma=0.05)
        start, goal = utils.edit_pairs(len(p), anchors)
        edit = Phi_src[goal] - Phi_src[start]
        real.append(accuracy_fn(Phi_tgt, start, goal, transport_fn(Phi_src, Phi_tgt, anchors, edit, p)))
        bad = utils.shuffle_anchor_pairing(Phi_tgt, anchors, g)
        shuffled.append(accuracy_fn(Phi_tgt, start, goal, transport_fn(Phi_src, bad, anchors, edit, p)))
        rand.append(accuracy_fn(Phi_tgt, start, goal, transport_fn(Phi_src, Phi_tgt, anchors, utils.random_edit_like(edit, g), p)))
    r, s, c = (sum(x) / len(x) for x in (real, shuffled, rand))
    assert r > 0.8 and r > s + 0.5 and r > c + 0.6, f"real {r:.2f}, shuffled anchors {s:.2f}, random edit {c:.2f}"
    print(f"All tests in `test_edit_transport_controls` passed! (real {r:.2f}, shuffled anchors {s:.2f}, random edit {c:.2f})")


def test_nuisance_share(student_fn):
    n_state, n_nuis = 6, 4
    Pi_state = _random_kernel(n_state, 11)
    for shared in (0.0, 0.99):
        Pi, state, nuis = utils.nuisance_world(Pi_state, n_nuis, shared)
        p = Pi.sum(1)
        k = 3
        H, _ = _oracle_embedding(Pi, k) if shared == 0.0 else (None, None)
        Phi = t.from_numpy(H) if H is not None else t.randn(len(p), k, generator=utils.make_generator(1), dtype=t.float64)
        Phi = Phi - (p[:, None] * Phi).sum(0)
        nuis_r2, state_r2 = student_fn(Phi, nuis, state, p)
        pn, Pn = p.numpy(), Phi.numpy()

        def oracle(labels, pn=pn, Pn=Pn):
            total = (pn[:, None] * Pn**2).sum()
            between = 0.0
            for c in np.unique(labels.numpy()):
                m = labels.numpy() == c
                mean = (pn[m, None] * Pn[m]).sum(0) / pn[m].sum()
                between += pn[m].sum() * (mean**2).sum()
            return between / total

        assert abs(float(nuis_r2) - oracle(nuis)) < 1e-9 and abs(float(state_r2) - oracle(state)) < 1e-9, (
            "R^2 is the p-weighted variance of the label-conditional means over the p-weighted total variance, summed over dimensions"
        )
    # exact cases: a function of the state only -> R^2 on state 1, on nuisance about 0 (independent views)
    Pi, state, nuis = utils.nuisance_world(Pi_state, n_nuis, 0.0)
    p = Pi.sum(1)
    F = t.randn(n_state, 2, generator=utils.make_generator(2), dtype=t.float64)[state]
    F = F - (p[:, None] * F).sum(0)
    nr, sr = student_fn(F, nuis, state, p)
    assert abs(float(sr) - 1) < 1e-9 and float(nr) < 1e-9, "an embedding that only depends on the state: share 1 on state, 0 on nuisance"
    G = t.randn(n_nuis, 2, generator=utils.make_generator(3), dtype=t.float64)[nuis]
    G = G - (p[:, None] * G).sum(0)
    nr, sr = student_fn(G, nuis, state, p)
    assert abs(float(nr) - 1) < 1e-9, "an embedding that only depends on the nuisance: share 1"
    Q = utils.random_rotation(2, utils.make_generator(4))
    a, b = student_fn(F + G, nuis, state, p), student_fn((F + G) @ Q.T, nuis, state, p)
    assert abs(float(a[0]) - float(b[0])) < 1e-9, "the share should not depend on the basis of the embedding"
    shifted = student_fn(F + G + 4, nuis, state, p * 3)
    assert np.allclose(shifted, a, atol=1e-8), "Normalise the weights and centre before computing either share."
    for constant in (0.0, 3.0):  # every photo at the same point: collapsed, wherever that point is
        try:
            student_fn(t.full_like(F, constant), nuis, state, p)
        except ValueError:
            continue
        raise AssertionError(f"A table in which every entry is {constant} has zero variance. Raise ValueError instead of returning a share.")
    print("All tests in `test_nuisance_share` passed!")


def test_compare_transport(student_fn):
    """Use a separate SciPy fit and brute-force nearest neighbours for all four conditions."""
    hints = {
        "real map": "Fit only the matching anchors with their weights. Score all ordered pairs of non-anchors.",
        "shuffled anchors": "Shuffle the target anchor rows for the fit only. Score against the original target.",
        "random edit": "Use the supplied source directions, match each edit's own length and apply the real rotation.",
        "untransported": "Keep each original source edit. Add it to the target start without a fitted map.",
    }
    for seed, n, k, sigma in [(0, 14, 2, 0.0), (1, 21, 3, 0.2), (5, 28, 4, 0.4)]:
        p, source, target, anchors, generator = _transport_setup(seed, n=n, k=k, sigma=sigma, n_anchors=k + 3)
        shuffled = anchors[t.randperm(len(anchors), generator=generator)]
        held = sorted(set(range(n)) - set(anchors.tolist()))
        start, goal = np.array([(a, b) for a in held for b in held if a != b]).T
        directions = t.randn(len(start), k, generator=generator, dtype=t.float64)
        args = (source, target, p, anchors, shuffled, directions)
        snapshots = [v.clone() for v in args]
        got = student_fn(*args)
        assert all(t.equal(v, old) for v, old in zip(args, snapshots)), "Keep the original inputs for the other controls."
        assert isinstance(got, dict) and got.keys() == hints.keys(), f"Return the four fractions under {list(hints)}."
        src, tgt = source.numpy(), target.numpy()
        weights = np.sqrt(p[anchors].numpy())[:, None]
        mapped = []
        for partner in (anchors, shuffled):
            rotation, _ = scipy.linalg.orthogonal_procrustes(weights * src[anchors.numpy()], weights * tgt[partner.numpy()])
            mapped.append(rotation)
        real, bad = mapped
        edits = src[goal] - src[start]
        radii = np.linalg.norm(edits, axis=1) / np.linalg.norm(directions.numpy(), axis=1)
        random = directions.numpy() * radii[:, None]
        for name, changes in zip(hints, (edits @ real, edits @ bad, random @ real, edits)):
            landed = tgt[start] + changes
            nearest = np.square(landed[:, None, :] - tgt).sum(axis=2).argmin(axis=1)
            want = np.mean(nearest == goal)
            assert abs(float(got[name]) - want) < 1e-6, (
                f"{name}, seed {seed}: got {float(got[name]):.4f}, expected {want:.4f}. {hints[name]}"
            )
    print("All tests in `test_compare_transport` passed!")
