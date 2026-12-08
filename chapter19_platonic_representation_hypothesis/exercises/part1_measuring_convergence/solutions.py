# %%


MAIN = __name__ == "__main__"

# %%

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import Tensor

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter19_platonic_representation_hypothesis.exercises.part1_measuring_convergence import tests, utils
from chapter19_platonic_representation_hypothesis.exercises.part1_measuring_convergence.utils import (
    N_ITEMS, WIDTHS, layer_stacks, local_global_worlds, make_generator, noise_pair, rotated_organism, shuffle_rows,
)
from chapter19_platonic_representation_hypothesis.exercises.prh_tools import mutual_knn_grid

if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    run_started = time.perf_counter()

# %%

def center_gram(K: Tensor) -> Tensor:
    """H K H with H = I - 11^T/n."""
    return K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()


if MAIN:
    tests.test_center_gram(center_gram)

# %%

def linear_cka(X: Tensor, Y: Tensor) -> Tensor:
    """Linear CKA with the plain (biased) estimator: the cosine between the two centred Gram matrices."""
    X, Y = X.double(), Y.double()
    Gx, Gy = X @ X.T, Y @ Y.T
    Kx, Ky = center_gram(Gx), center_gram(Gy)
    if Kx.norm() <= 1e-10 * Gx.norm() or Ky.norm() <= 1e-10 * Gy.norm():
        raise ValueError("a centred Gram matrix is zero (every example has the same vector): CKA is undefined")
    return (Kx * Ky).sum() / (Kx.norm() * Ky.norm())


if MAIN:
    tests.test_linear_cka(linear_cka)

# %%

if MAIN:
    for d in (16384, 4096):
        A, B = noise_pair(N_ITEMS, d, make_generator(d))
        print(f"two independent noise matrices, n = {N_ITEMS:,}, d = {d:>6,}: linear CKA = {float(linear_cka(A, B)):.3f}")

# %%

def knn_indices(X: Tensor, k: int) -> Tensor:
    """The `k` nearest neighbours of every example by cosine similarity, self excluded: `[..., n, d]` to `[..., n, k]`."""
    norms = X.norm(dim=-1, keepdim=True)
    if (norms == 0).any():
        raise ValueError("a zero vector has no cosine similarity")
    unit = X / norms
    similarity = unit @ unit.transpose(-1, -2)
    similarity = similarity.masked_fill(t.eye(X.shape[-2], dtype=t.bool, device=X.device), float("-inf"))
    return similarity.topk(k, dim=-1).indices


if MAIN:
    tests.test_knn_indices(knn_indices)

# %%

def mutual_knn(X: Tensor, Y: Tensor, k: int = 10) -> Tensor:
    """The average over examples of the fraction of their `k` neighbours that X and Y agree on."""
    nx, ny = knn_indices(X, k), knn_indices(Y, k)
    shared = (nx[:, :, None] == ny[:, None, :]).any(-1).sum(-1)
    return (shared.double() / k).mean()


if MAIN:
    tests.test_mutual_knn(mutual_knn)

# %%

def fit_procrustes(X: Tensor, Y: Tensor) -> Tensor:
    """The orthogonal matrix R that makes `X @ R` as close to `Y` as possible."""
    U, _, Vh = t.linalg.svd(X.double().T @ Y.double())
    return U @ Vh


def retrieval_at_1(X: Tensor, Y: Tensor) -> Tensor:
    """The fraction of examples whose nearest row of Y (cosine) is its own pair."""
    unit_x, unit_y = X / X.norm(dim=-1, keepdim=True), Y / Y.norm(dim=-1, keepdim=True)
    nearest = (unit_x @ unit_y.T).argmax(-1)
    return (nearest == t.arange(len(X), device=X.device)).double().mean()


if MAIN:
    tests.test_fit_procrustes(fit_procrustes)
    tests.test_retrieval_at_1(retrieval_at_1)

# %%

if MAIN:
    X, Y, R, labels = rotated_organism(seed=0)
    Y_shuffled = shuffle_rows(Y, 1.0, make_generator(1))
    train, test = slice(0, 512), slice(512, None)
    R_fit = fit_procrustes(X[train], Y[train]).float()
    print(f"rotated copy:  CKA {float(linear_cka(X, Y)):.3f}, mutual k-NN {float(mutual_knn(X, Y)):.3f}")
    print(f"               retrieval@1 without a map {float(retrieval_at_1(X[test], Y[test])):.3f} (chance {1 / 512:.3f})")
    print(f"               retrieval@1 after Procrustes fitted on the other 512 pairs {float(retrieval_at_1(X[test] @ R_fit, Y[test])):.3f}")
    print(f"shuffled rows: CKA {float(linear_cka(X, Y_shuffled)):.3f}, mutual k-NN {float(mutual_knn(X, Y_shuffled)):.3f} (chance {10 / (N_ITEMS - 1):.4f})")
    utils.plot_gram_matrices(X, Y, Y_shuffled, labels)

# %%

if MAIN:
    sweep = {"biased": [], "biased_shuffled": [], "mnn": [], "chance": []}
    for d in WIDTHS:
        A, B = noise_pair(N_ITEMS, d, make_generator(100 + d))
        g = make_generator(200 + d)
        orthogonal = (A[:, t.randperm(d, generator=g)] * (2 * t.randint(0, 2, (d,), generator=g) - 1))  # a signed permutation is a rotation
        sweep["biased"].append(float(linear_cka(A, B)))
        sweep["biased_shuffled"].append(float(linear_cka(A, shuffle_rows(orthogonal, 1.0, g))))
        sweep["mnn"].append(float(mutual_knn(A, B)))
        sweep["chance"].append(10 / (N_ITEMS - 1))
        print(f"d = {d:>6,}: biased CKA {sweep['biased'][-1]:.3f} (d/(d+n) = {d / (d + N_ITEMS):.3f}), rotated copy with shuffled rows {sweep['biased_shuffled'][-1]:.3f}, mutual k-NN {sweep['mnn'][-1]:.4f}")

# %%

def debiased_cka(X: Tensor, Y: Tensor) -> Tensor:
    """Linear CKA built on the unbiased HSIC estimator: about 0 for independent representations at any width."""
    X, Y = X.double(), Y.double()
    n = X.shape[0]
    if n < 4:
        raise ValueError("the unbiased HSIC estimate needs at least 4 examples")

    def hsic_u(K: Tensor, L: Tensor) -> Tensor:
        K, L = K - t.diag(t.diag(K)), L - t.diag(t.diag(L))
        first = (K * L).sum()
        second = K.sum() * L.sum() / ((n - 1) * (n - 2))
        third = 2 * (K.sum(0) @ L.sum(0)) / (n - 2)
        return (first + second - third) / (n * (n - 3))

    K, L = X @ X.T, Y @ Y.T
    denominator = hsic_u(K, K) * hsic_u(L, L)
    if denominator <= 0:
        raise ValueError("the unbiased HSIC of a representation with itself is not positive: CKA is undefined")
    return hsic_u(K, L) / denominator.sqrt()


if MAIN:
    tests.test_debiased_cka(debiased_cka)

# %%

if MAIN:
    sweep["debiased"], sweep["debiased_true"] = [], []
    for d in WIDTHS:
        A, B = noise_pair(N_ITEMS, d, make_generator(100 + d))
        g = make_generator(200 + d)
        orthogonal = (A[:, t.randperm(d, generator=g)] * (2 * t.randint(0, 2, (d,), generator=g) - 1))
        sweep["debiased"].append(float(debiased_cka(A, B)))
        sweep["debiased_true"].append(float(debiased_cka(A, orthogonal)))
        print(f"d = {d:>6,}: debiased CKA on independent noise {sweep['debiased'][-1]:+.4f}, on a rotated copy {sweep['debiased_true'][-1]:.3f}")

# %%

def permute_rows(stack: Tensor, generator: t.Generator) -> Tensor:
    """Re-pair the examples: ONE permutation applied to the rows of every layer of `[layers, n, d]`."""
    permutation = t.randperm(stack.shape[1], generator=generator).to(stack.device)
    return stack[:, permutation]


def null_of_max(As: Tensor, Bs: Tensor, n_perm: int, generator: t.Generator, statistic=mutual_knn_grid) -> Tensor:
    """The null distribution of the maximum of `statistic(As, Bs)` over all layer pairs, re-pairing the examples."""
    return t.stack([statistic(As, permute_rows(Bs, generator)).max() for _ in range(n_perm)])


def calibrated_p(observed: Tensor | float, null: Tensor) -> float:
    """(1 + number of null draws at least as large as `observed`) / (1 + number of draws)."""
    return float((1 + (null >= observed).sum()) / (1 + len(null)))


if MAIN:
    tests.test_permute_rows(permute_rows)
    tests.test_calibrated_p(calibrated_p)
    tests.test_null_of_max(null_of_max, mutual_knn_grid, calibrated_p, layer_stacks)

# %%

if MAIN:
    started = time.perf_counter()
    layer_counts, raw_max, right_band, single_band = [1, 3, 6, 12], [], [], []
    for layers in layer_counts:
        As, Bs = layer_stacks(N_ITEMS, 256, layers, 0.0, make_generator(10 + layers))
        observed = mutual_knn_grid(As, Bs).max()
        null = null_of_max(As, Bs, 200, make_generator(1))
        single = null_of_max(As[-1:], Bs[-1:], 200, make_generator(2))  # wrong: the null of one layer pair
        raw_max.append(float(observed))
        right_band.append(float(null.quantile(0.95)))
        single_band.append(float(single.quantile(0.95)))
        print(f"{layers:>2} layers per model: raw maximum {float(observed):.4f}; p against the null of the search {calibrated_p(observed, null):.3f}, against a single-pair null {calibrated_p(observed, single):.3f}")
    As, Bs = layer_stacks(N_ITEMS, 256, 12, 0.2, make_generator(7))
    observed = mutual_knn_grid(As, Bs).max()
    print(f"12 layers, planted signal 0.2: raw maximum {float(observed):.3f}, p against the null of the search {calibrated_p(observed, null_of_max(As, Bs, 200, make_generator(1))):.3f}")
    print(f"(took {time.perf_counter() - started:.0f} s)")
    utils.plot_layer_search(layer_counts, raw_max, right_band, single_band, "No shared signal: the maximum over layer pairs grows with the search")

# %%

def mst_edges(X: Tensor) -> set[tuple[int, int]]:
    """The edges (i < j) of the Euclidean minimum spanning tree of the rows of X, by Kruskal's algorithm."""
    n = X.shape[0]
    distance = t.cdist(X.double(), X.double())
    rows, cols = t.triu_indices(n, n, 1)
    order = distance[rows, cols].argsort().tolist()
    rows, cols = rows.tolist(), cols.tolist()
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges: set[tuple[int, int]] = set()
    for e in order:
        a, b = find(rows[e]), find(cols[e])
        if a != b:
            parent[a] = b
            edges.add((rows[e], cols[e]))
            if len(edges) == n - 1:
                break
    return edges


def edge_overlap(edges_a: set[tuple[int, int]], edges_b: set[tuple[int, int]]) -> float:
    """The fraction of A's edges that B also has."""
    return len(edges_a & edges_b) / len(edges_a)


if MAIN:
    tests.test_mst_edges(mst_edges)
    tests.test_edge_overlap(edge_overlap)

# %%

if MAIN:
    Xw, Ya, Yb, world_labels = local_global_worlds(seed=0)
    edge_sets = {"X": mst_edges(Xw), "Ya": mst_edges(Ya), "Yb": mst_edges(Yb)}
    
    def three_scores(Y: Tensor, key: str) -> tuple[float, float, float]:
        return float(linear_cka(Xw, Y)), float(mutual_knn(Xw, Y)), edge_overlap(edge_sets["X"], edge_sets[key])
    
    scores_a = three_scores(Ya, "Ya")
    print(f"(a) same neighbours, new layout: CKA {scores_a[0]:.3f}, mutual k-NN {scores_a[1]:.3f}, MST edge overlap {scores_a[2]:.3f}")

# %%

if MAIN:
    scores_b = three_scores(Yb, "Yb")
    print(f"(b) same layout, new neighbours: CKA {scores_b[0]:.3f}, mutual k-NN {scores_b[1]:.3f}, MST edge overlap {scores_b[2]:.3f}")
    rotated = Xw @ utils.random_rotation(32, make_generator(3))
    print(f"control, a rotated copy: CKA {float(linear_cka(Xw, rotated)):.3f}, mutual k-NN {float(mutual_knn(Xw, rotated)):.3f}, MST edge overlap {edge_overlap(edge_sets['X'], mst_edges(rotated)):.3f}")
    shuffled = shuffle_rows(Xw, 1.0, make_generator(4))
    print(f"control, shuffled rows: CKA {float(linear_cka(Xw, shuffled)):.3f}, mutual k-NN {float(mutual_knn(Xw, shuffled)):.3f}, MST edge overlap {edge_overlap(edge_sets['X'], mst_edges(shuffled)):.3f}")

# %%

if MAIN:
    centred = Xw - Xw.mean(0)
    layout = centred @ t.linalg.svd(centred, full_matrices=False).Vh[:2].T
    utils.plot_signature(sweep, Xw, Ya, Yb, edge_sets, layout)

# %%

if MAIN:
    n, d = 512, 2048
    A, B = noise_pair(n, d, make_generator(0))
    print(f"n = {n}, d = {d}: plain CKA {float(linear_cka(A, B)):.3f} (d/(d+n) = {d / (d + n):.3f}), debiased CKA {float(debiased_cka(A, B)):+.4f}")

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",
    "Q3": "",
    "Q4": "",
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
}

# %%

quiz = Quiz({
    "Q1": Interval("c", points=2),
    "Q2": Interval("c", points=3),
    "Q3": Interval("e", points=3),
    "Q4": Interval("c", points=2),
})
quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    started = time.perf_counter()
    A, B = noise_pair(4096, 4096, make_generator(0))
    q1_value = float(linear_cka(A, B))
    print(f"Q1: plain CKA at n = d = 4,096: {q1_value:.4f}")
    
    X, Y, _, _ = rotated_organism(seed=0)
    q2_values = [float(mutual_knn(X, shuffle_rows(Y, 0.5, make_generator(seed)))) for seed in range(3)]
    q2_value = float(np.mean(q2_values))
    print(f"Q2: mutual k-NN with half the rows shuffled, seeds 0-2: {[round(v, 3) for v in q2_values]}; mean {q2_value:.3f}")
    
    q3_p = []
    for dataset in range(20):
        As, Bs = layer_stacks(512, 256, 36, 0.0, make_generator(500 + dataset))
        observed = mutual_knn_grid(As, Bs).max()
        q3_p.append(calibrated_p(observed, null_of_max(As[-1:], Bs[-1:], 200, make_generator(2))))
    q3_value = float(np.mean(np.array(q3_p) <= 0.05))
    print(f"Q3: single-pair p over 20 datasets, 36 layers: {[round(p, 3) for p in q3_p]}; fraction at most 0.05: {q3_value:.2f}")
    
    q4_values = [float(debiased_cka(*noise_pair(256, 16384, make_generator(seed)))) for seed in range(10)]
    q4_value = float(np.mean(q4_values))
    print(f"Q4: debiased CKA at n = 256, d = 16,384, seeds 0-9: {[round(v, 4) for v in q4_values]}; mean {q4_value:+.4f} (sd over seeds {np.std(q4_values):.4f})")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    
    utils.plot_quiz_runs(
        q1={"d/(d+n)": [0.5], "measured": [q1_value]},
        q2={"unshuffled": [1.0], "half shuffled": q2_values, "(1-f)^2": [0.25], "all shuffled": [0.011]},
        q3={"single-pair p": q3_p, "alpha": [0.05]},
        q4={"debiased, per seed": q4_values, "mean": [q4_value]},
    )
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.05, 0.30, 0.70, 0.90], "Q2": [0.05, 0.20, 0.35, 0.65], "Q3": [0.10, 0.30, 0.60, 0.90], "Q4": [-0.05, -0.01, 0.01, 0.05]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q4": q4_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    print(f"whole notebook so far: {time.perf_counter() - run_started:.0f} s")

# %%

def cknna(X: Tensor, Y: Tensor, k: int = 10) -> Tensor:
    """CKA restricted to the pairs (i, j) where j is among i's k nearest neighbours in both X and Y."""
    X, Y = X.double(), Y.double()
    n = X.shape[0]
    Kc, Lc = center_gram(X @ X.T), center_gram(Y @ Y.T)
    mask_x = t.zeros(n, n, dtype=t.bool).scatter_(1, knn_indices(X, k), True)
    mask_y = t.zeros(n, n, dtype=t.bool).scatter_(1, knn_indices(Y, k), True)

    def align(A: Tensor, B: Tensor, mask: Tensor) -> Tensor:
        return (A * B * mask).sum()

    return align(Kc, Lc, mask_x & mask_y) / (align(Kc, Kc, mask_x) * align(Lc, Lc, mask_y)).sqrt()


if MAIN:
    tests.test_cknna(cknna, linear_cka)

# %%

if MAIN:
    for name, Y in [("(a) same neighbours, new layout", Ya), ("(b) same layout, new neighbours", Yb)]:
        print(f"{name}: CKA {float(linear_cka(Xw, Y)):.3f}, CKNNA (k = 10) {float(cknna(Xw, Y)):.3f}, mutual k-NN {float(mutual_knn(Xw, Y)):.3f}")

# %%
