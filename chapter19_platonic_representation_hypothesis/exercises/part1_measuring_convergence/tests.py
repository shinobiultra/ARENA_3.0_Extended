"""Tests for [19.1] Measuring Convergence. Each test checks your function against an independent oracle: a formula
written out the long way, a brute-force loop, scipy, or a small example worked by hand."""

from __future__ import annotations

import itertools

import numpy as np
import scipy.linalg
import scipy.sparse.csgraph
import scipy.spatial.distance
import torch as t


def _gen(seed: int) -> t.Generator:
    return t.Generator().manual_seed(seed)


def _rotation(dim: int, seed: int) -> t.Tensor:
    q, r = t.linalg.qr(t.randn(dim, dim, generator=_gen(seed), dtype=t.float64))
    return q * t.sign(t.diag(r))


def _close(a, b, atol: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= atol


def test_center_gram(center_gram) -> None:
    X = t.randn(9, 5, generator=_gen(0), dtype=t.float64)
    K = X @ X.T
    H = t.eye(9, dtype=t.float64) - t.ones(9, 9, dtype=t.float64) / 9
    out = center_gram(K)
    assert out.shape == K.shape, f"expected shape {tuple(K.shape)}, got {tuple(out.shape)}"
    assert t.allclose(out.double(), H @ K @ H, atol=1e-8), "center_gram(K) should equal H K H with H = I - 11^T/n"
    assert t.allclose(out.double().sum(0), t.zeros(9, dtype=t.float64), atol=1e-8), "every column of a centred Gram matrix sums to 0"
    print("All tests in `test_center_gram` passed!")


def test_linear_cka(linear_cka) -> None:
    X = t.randn(64, 12, generator=_gen(1))
    Y = t.randn(64, 20, generator=_gen(2))
    # Oracle: the formula with an explicit centring matrix, in numpy.
    Xn, Yn = X.double().numpy(), Y.double().numpy()
    H = np.eye(64) - 1 / 64
    Kx, Ky = H @ Xn @ Xn.T @ H, H @ Yn @ Yn.T @ H
    expected = (Kx * Ky).sum() / (np.linalg.norm(Kx) * np.linalg.norm(Ky))
    assert _close(linear_cka(X, Y), expected, 1e-5), f"linear_cka should be {expected:.5f}, got {float(linear_cka(X, Y)):.5f}"
    R = _rotation(12, 3).float()
    assert _close(linear_cka(X, X @ R), 1.0, 1e-5), "a rotated copy has the same Gram matrix, so CKA must be 1"
    assert _close(linear_cka(X, 7.5 * X), 1.0, 1e-5), "CKA must not change when a representation is rescaled"
    assert _close(linear_cka(X, X + 3.0), 1.0, 1e-5), "CKA must not change when a constant is added to every example (centring)"
    tiny = 1e-6 * t.arange(1, 5, dtype=t.float64)[:, None]
    try:
        scaled = linear_cka(tiny, tiny)
    except ValueError as exc:
        raise AssertionError("Small vectors can still vary. Compare the centred norm with its own raw norm, using a relative cutoff.") from exc
    assert _close(scaled, 1.0), "Rescaling both inputs by 1e-6 must preserve the score for an exact copy."
    for left, right in [(t.ones(16, 4), Y[:16]), (X[:16], t.zeros(16, 5)), (X[:16], 1 + 1e-6 * Y[:16])]:
        try:
            linear_cka(left, right)
        except ValueError:
            continue
        raise AssertionError("Check both centred Gram norms against 1e-10 times their own uncentred norms, including zero.")
    print("All tests in `test_linear_cka` passed!")


def test_knn_indices(knn_indices) -> None:
    X = t.randn(30, 6, generator=_gen(4), dtype=t.float64)
    out = knn_indices(X, 4)
    assert out.shape == (30, 4), f"expected shape (30, 4), got {tuple(out.shape)}"
    assert not (out == t.arange(30)[:, None]).any(), "an example is not its own neighbour: exclude self"
    # Oracle: cosine similarity row by row, sorted with numpy.
    unit = X.numpy() / np.linalg.norm(X.numpy(), axis=1, keepdims=True)
    S = unit @ unit.T
    for i in range(30):
        order = [j for j in np.argsort(-S[i]) if j != i][:4]
        assert set(out[i].tolist()) == set(order), f"row {i}: expected neighbours {sorted(order)}, got {sorted(out[i].tolist())}"
    scaled = X * t.rand(30, 1, generator=_gen(5), dtype=t.float64).add(0.1)
    assert (knn_indices(scaled, 4).sort(-1).values == out.sort(-1).values).all(), "cosine neighbours don't change when you rescale an example"
    batch = t.stack([X, X.flip(0)]).unsqueeze(0)
    batched = knn_indices(batch, 4)
    assert batched.shape == (1, 2, 30, 4), "Preserve every batch dimension before the example and feature axes."
    assert t.equal(batched[0, 1].sort(-1).values, (29 - out.flip(0)).sort(-1).values), "Each batch needs its own neighbours."
    duplicate = t.tensor([[1., 0.], [1., 0.], [0., 1.], [1., -1.]])
    nearest = knn_indices(duplicate, 1)
    assert nearest[:2, 0].tolist() == [1, 0], (
        "Two different rows can coincide. Exclude the query by its index rather than dropping the first match."
    )
    try:
        knn_indices(t.cat([X, t.zeros_like(X[:1])]), 4)
    except ValueError:
        pass
    else:
        raise AssertionError("A zero row has undefined cosine similarity. Raise ValueError before normalising.")
    print("All tests in `test_knn_indices` passed!")


def test_mutual_knn(mutual_knn) -> None:
    X = t.randn(40, 8, generator=_gen(6), dtype=t.float64)
    Y = t.randn(40, 11, generator=_gen(7), dtype=t.float64)

    def similarities(M):
        unit = M.numpy() / np.linalg.norm(M.numpy(), axis=1, keepdims=True)
        return unit @ unit.T

    sx, sy = similarities(X), similarities(Y)
    for k in (3, 5):
        nx = [set([j for j in np.argsort(-sx[i]) if j != i][:k]) for i in range(40)]
        ny = [set([j for j in np.argsort(-sy[i]) if j != i][:k]) for i in range(40)]
        expected = np.mean([len(a & b) / k for a, b in zip(nx, ny)])
        try:
            got = float(mutual_knn(X, Y, k=k))
        except (RuntimeError, ValueError) as exc:
            raise AssertionError("X and Y can have different widths. Compute their neighbours separately, then compare row indices.") from exc
        assert _close(got, expected, 1e-6), f"k={k}: expected {expected:.4f}, got {got:.4f}. Compare sets per row, regardless of rank."
    assert _close(mutual_knn(X, X, k=5), 1.0), "a representation shares all its neighbours with itself"
    columns = t.randperm(8, generator=_gen(8))
    assert _close(mutual_knn(X, X[:, columns], k=5), 1.0), "permuting the features (columns) changes no similarity: 1.0"
    rows = t.randperm(40, generator=_gen(9))
    assert float(mutual_knn(X, X[rows], k=5)) < 0.5, "shuffling the rows breaks the pairing: the score should drop"
    print("All tests in `test_mutual_knn` passed!")


def test_compare_neighbours(compare_neighbours) -> None:
    """Independent cosine distances and row-wise centring on interleaved clusters of different sizes."""
    labels = t.tensor([8, 2, 8, 5, 2, 5, 8, 5, 5, 2, 8, 8])
    groups = labels.numpy()
    rng = np.random.default_rng(42)
    # Neither candidate is an exact copy. The test should catch a hard-coded centred score of one.
    views = rng.normal(size=(3, len(labels), 6))
    views[1] += views[0]
    original = t.from_numpy(views.copy())

    def lists(M, k):
        distance = scipy.spatial.distance.cdist(M, M, metric="cosine")
        np.fill_diagonal(distance, np.inf)
        return distance.argsort(1)[:, :k]

    def overlap(a, b):
        return np.mean([len(set(x) & set(y)) / len(x) for x, y in zip(a, b)])

    def count(a):
        return sum(groups[i] != groups[j] for i, row in enumerate(a) for j in row)

    for k in (1, 3):
        actual = compare_neighbours(*original, labels, k=k)
        assert t.equal(original, t.from_numpy(views)), "Centre a copy so later comparisons can still use the original rows."
        assert isinstance(actual, t.Tensor) and actual.shape == (2, 3), "Return two rows (moved, redrawn) with three columns."
        raw = [lists(M, k) for M in views]
        centred = [lists(np.stack([x - M[groups == g].mean(0) for x, g in zip(M, groups)]), k) for M in views]
        for i, name in enumerate(("moved", "redrawn"), start=1):
            row = actual[i - 1]
            assert _close(row[0], overlap(raw[0], raw[i])), f"{name}: start from the original cosine neighbours at k={k}."
            assert _close(row[1], count(raw[0]) + count(raw[i])), f"{name}: count directed slots crossing labels in both raw lists."
            assert _close(row[2], overlap(centred[0], centred[i])), (
                f"{name}: subtract each group's own mean separately in each view, then search over all rows."
            )
    print("All tests in `test_compare_neighbours` passed!")


def test_fit_procrustes(fit_procrustes) -> None:
    X = t.randn(100, 10, generator=_gen(10), dtype=t.float64)
    R = _rotation(10, 11)
    out = fit_procrustes(X, X @ R).double()
    assert out.shape == (10, 10), f"expected a 10 x 10 matrix, got {tuple(out.shape)}"
    assert t.allclose(out.T @ out, t.eye(10, dtype=t.float64), atol=1e-6), "the map must be orthogonal: R^T R = I"
    assert t.allclose(out, R, atol=1e-6), "on an exactly rotated copy the fitted map must be the rotation itself"
    Y = t.randn(100, 10, generator=_gen(12), dtype=t.float64)
    expected, _ = scipy.linalg.orthogonal_procrustes(X.numpy(), Y.numpy())
    assert np.allclose(fit_procrustes(X, Y).double().numpy(), expected, atol=1e-6), "doesn't match scipy.linalg.orthogonal_procrustes"
    print("All tests in `test_fit_procrustes` passed!")


def test_retrieval_at_1(retrieval_at_1) -> None:
    X = t.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    Y = t.tensor([[2.0, 0.1], [0.1, 3.0], [0.0, 1.0]])
    # Row 0 finds row 0 (cosine 0.999); row 1 finds row 2 (1.000 beats 0.999); row 2 finds row 0 (0.742 beats 0.730 and 0.707).
    assert _close(retrieval_at_1(X, Y), 1 / 3, 1e-6), f"hand-worked example: expected 1/3, got {float(retrieval_at_1(X, Y)):.4f}"
    Z = t.randn(50, 6, generator=_gen(13))
    assert _close(retrieval_at_1(Z, 5 * Z), 1.0), "every example's nearest neighbour in a rescaled copy is itself"
    print("All tests in `test_retrieval_at_1` passed!")


def _hsic_u_statistic(K: np.ndarray, L: np.ndarray) -> float:
    """The unbiased HSIC as its U-statistic definition: an average over all ordered 4-tuples of distinct examples."""
    n = len(K)
    total, count = 0.0, 0
    for i, j, q, r in itertools.permutations(range(n), 4):
        total += K[i, j] * L[i, j] + K[i, j] * L[q, r] - 2 * K[i, j] * L[i, q]
        count += 1
    return total / count


def test_debiased_cka(debiased_cka) -> None:
    for seed_x, seed_y in [(14, 15), (0, 11)]:
        X = t.randn(7, 3, generator=_gen(seed_x), dtype=t.float64)
        Y = t.randn(7, 4, generator=_gen(seed_y), dtype=t.float64)
        K, L = (X @ X.T).numpy(), (Y @ Y.T).numpy()
        expected = _hsic_u_statistic(K, L) / np.sqrt(_hsic_u_statistic(K, K) * _hsic_u_statistic(L, L))
        got = float(debiased_cka(X, Y))
        assert _close(got, expected, 1e-6), (
            f"Seven examples, exact U-statistic: expected {expected:+.5f}, got {got:+.5f}. Keep the sign of the cross-HSIC."
        )
    four = t.arange(1, 5, dtype=t.float64)[:, None]
    try:
        smallest = debiased_cka(four, four)
    except ValueError as exc:
        raise AssertionError("Four distinct examples already suffice for the U-statistic.") from exc
    assert _close(smallest, 1.0), "The four-row input [1, 2, 3, 4] has a positive self-HSIC and aligns with itself."
    for left, right, reason in [
        (X[:3], Y[:3], "Fewer than four examples cannot supply four distinct indices."),
        (t.zeros_like(X), Y, "The first self-HSIC is zero."),
        (X, t.zeros_like(Y), "The second self-HSIC is zero."),
    ]:
        try:
            debiased_cka(left, right)
        except ValueError:
            continue
        raise AssertionError(f"{reason} Raise ValueError before dividing.")
    Z = t.randn(256, 32, generator=_gen(16))
    assert _close(debiased_cka(Z, Z @ _rotation(32, 17).float()), 1.0, 1e-4), "a rotated copy must give 1"
    for d in (64, 1024, 8192):
        values = [float(debiased_cka(t.randn(256, d, generator=_gen(100 + 3 * s + d)), t.randn(256, d, generator=_gen(101 + 3 * s + d)))) for s in range(3)]
        assert abs(np.mean(values)) < 0.02, f"independent noise at width {d}: debiased CKA should be about 0, got {np.mean(values):.3f}"
    print("All tests in `test_debiased_cka` passed!")


def test_permute_rows(permute_rows) -> None:
    stack = t.arange(5 * 20 * 3, dtype=t.float32).reshape(5, 20, 3)
    out = permute_rows(stack, _gen(18))
    assert out.shape == stack.shape, f"expected shape {tuple(stack.shape)}, got {tuple(out.shape)}"
    rows = [((out[layer, :, 0] - layer * 60) / 3).long() for layer in range(5)]
    assert sorted(rows[0].tolist()) == list(range(20)), "the rows must be a permutation of the originals"
    assert all((r == rows[0]).all() for r in rows), "use ONE permutation for every layer: re-pairing is about examples, not layers"
    assert (rows[0] != t.arange(20)).any(), "the rows came back in their original order"
    permutation = t.randperm(20, generator=_gen(18))
    assert t.equal(out, stack[:, permutation]), "Use the supplied generator with randperm and keep every row's features together."
    print("All tests in `test_permute_rows` passed!")


def test_calibrated_p(calibrated_p) -> None:
    null = t.tensor([0.1, 0.2, 0.3, 0.4])
    assert _close(calibrated_p(0.35, null), 2 / 5), "one draw (0.4) is at least as large: (1 + 1) / (1 + 4)"
    assert _close(calibrated_p(0.3, null), 3 / 5), "ties count as at least as large: (1 + 2) / (1 + 4)"
    assert _close(calibrated_p(0.9, null), 1 / 5), "the smallest possible p with 4 draws is 1/5, never 0"
    print("All tests in `test_calibrated_p` passed!")


def test_null_of_max(null_of_max, mutual_knn_grid, calibrated_p, layer_stacks) -> None:
    """Check the statistic and shared permutations directly, then run a small calibration sanity check."""
    A, B = layer_stacks(12, 4, 2, 0.0, _gen(102))
    A = A[:1]

    def dot_grid(left, right):
        return t.einsum("aij,bij->ab", left.double(), right.double())

    rng = _gen(103)
    expected = []
    for _ in range(7):
        permuted = B[:, t.randperm(12, generator=rng)]
        expected.append(max(float((A[0].double() * layer.double()).sum()) for layer in permuted))
    sample = null_of_max(A, B, 7, _gen(103), statistic=dot_grid)
    assert sample.shape == (7,) and np.allclose(sorted(sample.tolist()), sorted(expected), atol=1e-5), (
        "Use the supplied statistic on the full grid, re-pair all layers of B together and take one maximum per draw."
    )
    p_values = []
    for seed in range(20):
        A, B = layer_stacks(128, 32, 8, 0.0, _gen(200 + seed))
        observed = mutual_knn_grid(A, B).max()
        null = null_of_max(A, B, 49, _gen(300 + seed))
        assert null.shape == (49,), f"one maximum per permutation: expected shape (49,), got {tuple(null.shape)}"
        p_values.append(calibrated_p(observed, null))
    mean_p, small = float(np.mean(p_values)), float(np.mean(np.array(p_values) <= 0.1))
    assert 0.3 <= mean_p <= 0.7, f"no signal: the mean p over 20 datasets should be about 0.5, got {mean_p:.2f}"
    assert small <= 0.3, f"no signal: p <= 0.1 should happen in about 10% of datasets, got {small:.0%}"
    # Stacks whose layers are all the same layer: the maximum over pairs is then the score of one pair, and a null
    # that re-pairs each layer independently would take the maximum of 64 different re-pairings instead.
    p_identical = []
    for seed in range(20):
        A, B = layer_stacks(128, 32, 1, 0.0, _gen(500 + seed))
        A, B = A.expand(8, -1, -1), B.expand(8, -1, -1)
        p_identical.append(calibrated_p(mutual_knn_grid(A, B).max(), null_of_max(A, B, 49, _gen(600 + seed))))
    mean_identical = float(np.mean(p_identical))
    assert 0.3 <= mean_identical <= 0.7, f"identical layers, no signal: the mean p should be about 0.5, got {mean_identical:.2f} (use ONE re-pairing for every layer)"
    A, B = layer_stacks(128, 32, 8, 1.0, _gen(400))
    p_signal = calibrated_p(mutual_knn_grid(A, B).max(), null_of_max(A, B, 49, _gen(401)))
    assert p_signal <= 0.05, f"a planted shared signal must give a small p, got {p_signal:.3f}"
    print("All tests in `test_null_of_max` passed!")


def test_mst_edges(mst_edges) -> None:
    X = t.randn(40, 3, generator=_gen(19), dtype=t.float64)
    edges = mst_edges(X)
    assert len(edges) == 39, f"a spanning tree of 40 points has 39 edges, got {len(edges)}"
    assert all(a < b for a, b in edges), "write each edge as (i, j) with i < j"
    D = scipy.spatial.distance.cdist(X.numpy(), X.numpy())
    expected = scipy.sparse.csgraph.minimum_spanning_tree(D).sum()
    got = sum(D[a, b] for a, b in edges)
    assert abs(got - expected) < 1e-8, f"total length {got:.4f}, but the minimum spanning tree has {expected:.4f}"
    line = t.tensor([[0.0], [1.0], [3.0], [6.0]])
    assert mst_edges(line) == {(0, 1), (1, 2), (2, 3)}, "points on a line: the tree joins neighbours"
    repeated = mst_edges(t.tensor([[0.0], [0.0], [1.0]]))
    assert repeated in ({(0, 1), (0, 2)}, {(0, 1), (1, 2)}), (
        "Coincident points are distinct vertices. Keep their zero-length edge, then use either tied unit edge."
    )
    print("All tests in `test_mst_edges` passed!")


def test_edge_overlap(edge_overlap) -> None:
    a = {(0, 1), (1, 2), (2, 3), (3, 4)}
    assert _close(edge_overlap(a, a), 1.0)
    assert _close(edge_overlap(a, {(0, 1), (2, 3), (0, 4), (1, 3)}), 0.5), "two of A's four edges are in B"
    prefix = {(0, 1), (1, 2)}
    assert _close(edge_overlap(prefix, {(0, 1)}), 0.5), "One of A's two edges survives. Divide by the size of A."
    assert _close(edge_overlap({(0, 1)}, prefix), 1.0), "Every edge of the smaller reference set survives."
    assert _close(edge_overlap(a, {(5, 6), (6, 7), (7, 8), (8, 9)}), 0.0)
    print("All tests in `test_edge_overlap` passed!")


def test_cknna(cknna, linear_cka) -> None:
    X = t.randn(24, 5, generator=_gen(20), dtype=t.float64)
    Y = X @ _rotation(5, 21) + 0.3 * t.randn(24, 5, generator=_gen(22), dtype=t.float64)
    # Oracle: with k = n - 1 every off-diagonal pair counts, so CKNNA is CKA with the diagonals left out.
    H = np.eye(24) - 1 / 24
    Kc, Lc = H @ X.numpy() @ X.numpy().T @ H, H @ Y.numpy() @ Y.numpy().T @ H
    off = ~np.eye(24, dtype=bool)
    expected = (Kc * Lc)[off].sum() / np.sqrt((Kc * Kc)[off].sum() * (Lc * Lc)[off].sum())
    got = float(cknna(X, Y, k=23))
    assert _close(got, expected, 1e-6), f"with k = n - 1, CKNNA should be {expected:.5f} (CKA without the diagonal), got {got:.5f}"
    assert _close(cknna(X, X @ _rotation(5, 23), k=5), 1.0, 1e-6), "a rotated copy must give 1"

    def knn_mask(Z: np.ndarray, k: int) -> np.ndarray:  # cosine neighbours, self excluded
        U = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        S = U @ U.T
        np.fill_diagonal(S, -np.inf)
        M = np.zeros(S.shape, dtype=bool)
        np.put_along_axis(M, np.argsort(-S, axis=1)[:, :k], True, axis=1)
        return M

    mx, my = knn_mask(X.numpy(), 5), knn_mask(Y.numpy(), 5)
    local = (Kc * Lc * (mx & my)).sum() / np.sqrt((Kc * Kc * mx).sum() * (Lc * Lc * my).sum())
    assert abs(local - expected) > 1e-3, "test setup: with k = 5 the neighbour mask must matter"
    got = float(cknna(X, Y, k=5))
    assert _close(got, local, 1e-6), (
        f"with k = 5, CKNNA should be {local:.5f}, got {got:.5f}. Only pairs that are neighbours in both X and Y count in the "
        "numerator; each normaliser uses its own space's neighbours."
    )
    print("All tests in `test_cknna` passed!")
