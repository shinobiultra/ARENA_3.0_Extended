"""Measuring tools shared by the lessons of chapter 19: kernels, CKA, mutual nearest neighbours and a permutation null.

You write every one of these yourself in [19.1]; this file holds the same functions, plain and tested against your
solutions, so that later lessons can import them instead of pasting them again:

    from prh_tools import debiased_cka, mutual_knn, mutual_knn_grid, null_of_max, calibrated_p

Conventions. A *representation* is an `[n, d]` tensor: one row per example, the same examples in the same order for
every model. A *stack* is `[layers, n, d]`. Kernel arithmetic runs in float64. Nothing here needs a GPU, but every
function runs on whatever device its input is on.
"""

from __future__ import annotations

from typing import Callable

import torch as t
from torch import Tensor


def center_gram(K: Tensor) -> Tensor:
    """H K H with H = I - 11^T/n: subtract each row's mean, each column's mean, add back the overall mean."""
    return K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()


def linear_cka(X: Tensor, Y: Tensor) -> Tensor:
    """Linear CKA with the plain (biased) HSIC estimator: <Kx, Ky> / (|Kx| |Ky|) for the centred Gram matrices."""
    X, Y = X.double(), Y.double()
    Gx, Gy = X @ X.T, Y @ Y.T
    Kx, Ky = center_gram(Gx), center_gram(Gy)
    if Kx.norm() <= 1e-10 * Gx.norm() or Ky.norm() <= 1e-10 * Gy.norm():
        raise ValueError("a centred Gram matrix is zero (every example has the same vector): CKA is undefined")
    return (Kx * Ky).sum() / (Kx.norm() * Ky.norm())


def _hsic(K: Tensor, L: Tensor) -> Tensor:
    """Song et al.'s unbiased HSIC estimate: zero the diagonals, then correct for the missing terms."""
    n = K.shape[0]
    K, L = K - t.diag(t.diag(K)), L - t.diag(t.diag(L))
    first = (K * L).sum()
    second = K.sum() * L.sum() / ((n - 1) * (n - 2))
    third = 2 * (K.sum(0) @ L.sum(0)) / (n - 2)
    return (first + second - third) / (n * (n - 3))


def debiased_cka(X: Tensor, Y: Tensor) -> Tensor:
    """Linear CKA built on the unbiased HSIC estimator: about 0 for independent representations at any width."""
    X, Y = X.double(), Y.double()
    n = X.shape[0]
    if n < 4:
        raise ValueError("the unbiased HSIC estimate needs at least 4 examples")
    K, L = X @ X.T, Y @ Y.T
    denominator = _hsic(K, K) * _hsic(L, L)
    if denominator <= 0:
        raise ValueError("the unbiased HSIC of a representation with itself is not positive: CKA is undefined")
    return _hsic(K, L) / denominator.sqrt()


def knn_indices(X: Tensor, k: int) -> Tensor:
    """The `k` nearest neighbours of every example by cosine similarity, self excluded: `[..., n, d]` to `[..., n, k]`."""
    norms = X.norm(dim=-1, keepdim=True)
    if (norms == 0).any():
        raise ValueError("a zero vector has no cosine similarity")
    unit = X / norms
    similarity = unit @ unit.transpose(-1, -2)
    similarity = similarity.masked_fill(t.eye(X.shape[-2], dtype=t.bool, device=X.device), float("-inf"))
    return similarity.topk(k, dim=-1).indices


def mutual_knn(X: Tensor, Y: Tensor, k: int = 10) -> Tensor:
    """The average over examples of the fraction of their `k` neighbours that X and Y agree on."""
    nx, ny = knn_indices(X, k), knn_indices(Y, k)
    shared = (nx[:, :, None] == ny[:, None, :]).any(-1).sum(-1)
    return (shared.double() / k).mean()


def knn_adjacency(X: Tensor, k: int) -> Tensor:
    """Float 0/1 adjacency `[..., n, n]` of the k-nearest-neighbour graph (row i marks i's neighbours)."""
    adjacency = t.zeros(*X.shape[:-2], X.shape[-2], X.shape[-2], device=X.device)
    return adjacency.scatter_(-1, knn_indices(X, k), 1.0)


def mutual_knn_grid(As: Tensor, Bs: Tensor, k: int = 10) -> Tensor:
    """`mutual_knn` for every pair of layers: stacks `[La, n, d]` and `[Lb, n, d]` give `[La, Lb]`."""
    n = As.shape[1]
    return t.einsum("aij,bij->ab", knn_adjacency(As, k), knn_adjacency(Bs, k)).double() / (n * k)


def fit_procrustes(X: Tensor, Y: Tensor) -> Tensor:
    """The orthogonal matrix R that makes `X @ R` as close to `Y` as possible (orthogonal Procrustes)."""
    U, _, Vh = t.linalg.svd(X.double().T @ Y.double())
    return U @ Vh


def retrieval_at_1(X: Tensor, Y: Tensor) -> Tensor:
    """The fraction of examples whose nearest row of Y (cosine) is its own pair."""
    unit_x, unit_y = X / X.norm(dim=-1, keepdim=True), Y / Y.norm(dim=-1, keepdim=True)
    nearest = (unit_x @ unit_y.T).argmax(-1)
    return (nearest == t.arange(len(X), device=X.device)).double().mean()


def permute_rows(stack: Tensor, generator: t.Generator) -> Tensor:
    """Re-pair the examples: draw ONE permutation and apply it to the rows of every layer of `[layers, n, d]`."""
    permutation = t.randperm(stack.shape[1], generator=generator).to(stack.device)
    return stack[:, permutation]


def null_of_max(
    As: Tensor,
    Bs: Tensor,
    n_perm: int,
    generator: t.Generator,
    statistic: Callable[[Tensor, Tensor], Tensor] = mutual_knn_grid,
) -> Tensor:
    """The null distribution of the maximum of `statistic(As, Bs)` over all layer pairs, re-pairing the examples."""
    return t.stack([statistic(As, permute_rows(Bs, generator)).max() for _ in range(n_perm)])


def calibrated_p(observed: Tensor | float, null: Tensor) -> float:
    """The permutation p-value: (1 + number of null draws at least as large as `observed`) / (1 + number of draws)."""
    return float((1 + (null >= observed).sum()) / (1 + len(null)))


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
