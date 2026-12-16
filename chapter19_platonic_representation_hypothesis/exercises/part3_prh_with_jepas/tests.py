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
    bad = {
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
        assert np.allclose(mu.numpy()[: k + 2], mu_oracle[: k + 2], atol=1e-10), (
            "the returned eigenvalues should start mu_0 = 1, mu_1, ... (descending, constant mode included)"
        )
        # same subspace and same geometry: after the best rotation the two embeddings coincide
        assert _oracle_misalignment(Phi.numpy(), H, p.numpy()) < 1e-8, "Phi spans a different subspace from the brute-force one"
        # a world with a known answer: two groups joined weakly give a +-1 split as the first mode
    Pi = utils.ring_world(utils.WIDE_TILT)
    Phi, mu = student_fn(Pi, 1)
    g = utils.group_of_state()
    side = (g >= 2).double()  # the AB | CD split
    assert abs(float(t.corrcoef(t.stack([Phi[:, 0], side]))[0, 1])) > 0.999, "the wide-gap world's first mode should be AB | CD"
    assert abs(float(mu[1] - mu[2]) - 0.1071) < 1e-3, "the eigengap of the wide world should be about 0.107"
    print("All tests in `test_spectral_embedding` passed!")


def test_weighted_procrustes(student_fn):
    n, k = 15, 3
    Pi = _random_kernel(n, 5)
    p = Pi.sum(1)
    g = utils.make_generator(6)
    Phi2 = t.randn(n, k, generator=g, dtype=t.float64)
    Q0 = t.from_numpy(_random_rotation(k, 7))
    # an exact rotation is recovered: Phi1(z) = Q0 Phi2(z), i.e. rows Phi2 @ Q0^T
    Q = student_fn(Phi2 @ Q0.T, Phi2, p)
    assert tuple(Q.shape) == (k, k) and t.allclose(Q @ Q.T, t.eye(k, dtype=t.float64), atol=1e-10), "Q should be a k x k orthogonal matrix"
    assert t.allclose(Q, Q0, atol=1e-9), "an exact rotation Phi1 = Q0 Phi2 should be recovered"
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
    # tied eigengap: no finite bound
    tied = utils.ring_world(utils.TIED_TILT)
    err, bound = student_fn(utils.ring_world(0.5), tied, 1)
    assert bound == float("inf"), "when K_2 has a tie at the cut (delta = 0), no bound applies: return inf"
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


def _oracle_heldout(Phi1: np.ndarray, Phi2: np.ndarray, p: np.ndarray, fit: np.ndarray) -> float:
    """Fit the rotation on the `fit` rows only (sqrt(p)-weighted scipy Procrustes), then the p-weighted RMS on the other rows."""
    w = np.sqrt(p[fit])[:, None]
    R, _ = scipy.linalg.orthogonal_procrustes(w * Phi2[fit], w * Phi1[fit])
    held = ~fit
    return float(np.sqrt((p[held] * ((Phi2[held] @ R - Phi1[held]) ** 2).sum(1)).sum() / p[held].sum()))


def test_heldout_misalignment(student_fn):
    n, k = 20, 2
    p = _random_kernel(n, 21).sum(1)
    g = utils.make_generator(22)
    Phi2 = t.randn(n, k, generator=g, dtype=t.float64)
    Q0 = t.from_numpy(_random_rotation(k, 23))
    fit = t.arange(n) % 2 == 0
    # an exact rotation on every state: nothing is left on the held-out states either
    assert student_fn(Phi2 @ Q0.T, Phi2, p, fit) < 1e-8, "an exact rotation should leave no held-out misalignment"
    # a noisy pair, non-uniform marginal: matches the numpy oracle (rotation fitted on `fit` with weights p, error on the rest, weighted by p)
    Phi1 = Phi2 @ Q0.T + 0.3 * t.randn(n, k, generator=g, dtype=t.float64)
    want = _oracle_heldout(Phi1.numpy(), Phi2.numpy(), p.numpy(), fit.numpy())
    got = student_fn(Phi1, Phi2, p, fit)
    assert abs(got - want) < 1e-8, f"held-out misalignment {got:.5f}, expected {want:.5f}: fit on the `fit` states only, weight by p, divide by the held-out p mass"
    # the two observers agree on the fit states only. The held-out states are unrelated, and a rotation fitted on them would hide that
    Phi1 = t.where(fit[:, None], Phi2 @ Q0.T, t.randn(n, k, generator=g, dtype=t.float64))
    want = _oracle_heldout(Phi1.numpy(), Phi2.numpy(), p.numpy(), fit.numpy())
    got = student_fn(Phi1, Phi2, p, fit)
    assert want > 0.5 and abs(got - want) < 1e-8, f"held-out misalignment {got:.5f}, expected {want:.5f}: the rotation must come from the fit states, not the held-out ones"
    # swapping the roles of the two halves changes the answer: the mask is not symmetric
    assert abs(student_fn(Phi1, Phi2, p, ~fit) - _oracle_heldout(Phi1.numpy(), Phi2.numpy(), p.numpy(), ~fit.numpy())) < 1e-8
    try:
        student_fn(Phi1, Phi2, p, t.ones(n, dtype=t.bool))
    except ValueError:
        pass
    else:
        raise AssertionError("with no held-out states there is nothing to evaluate: raise ValueError")
    print("All tests in `test_heldout_misalignment` passed!")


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
    p, Phi_src, Phi_tgt, anchors, g = _transport_setup(0, sigma=0.2)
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


def test_edit_landing_accuracy(student_fn):
    n, k = 12, 2
    Phi = t.randn(n, k, generator=utils.make_generator(0), dtype=t.float64)
    start, goal = utils.edit_pairs(n, t.tensor([0]))
    exact = Phi[goal] - Phi[start]
    assert student_fn(Phi, start, goal, exact) == 1.0, "the exact edit lands on the goal state"
    assert student_fn(Phi, start, goal, t.zeros_like(exact)) < 0.2, "no edit leaves the embedding at its start state, not the goal"
    off = t.zeros_like(exact)
    wrong = student_fn(Phi, start, goal, exact + 100.0)
    assert wrong < 0.2, "far from every state it lands on the nearest state, which is rarely the goal"
    half = exact.clone()
    half[: len(half) // 2] = 0.0
    assert abs(student_fn(Phi, start, goal, half) - 0.5) < 0.1, "accuracy is the fraction of edits whose nearest state is the goal"
    print("All tests in `test_edit_landing_accuracy` passed!")


def test_edit_transport_controls(transport_fn, accuracy_fn):
    """The real map beats the shuffled-anchor and random-edit controls, with the margins the lesson shows."""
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

        def oracle(labels):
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
    print("All tests in `test_nuisance_share` passed!")
