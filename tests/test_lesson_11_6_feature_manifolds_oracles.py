"""11.6's exercise tests must pass the solutions and fail deliberately wrong variants of each method.

The two model-reading exercises (`sae_acts_for_tokens` on GPT-2, `collect_last_token_resid` on Mistral 7B) are checked
inside the notebook run, against the models themselves, so they aren't repeated here.
"""

import importlib
import math
import sys
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter11_representation_geometry" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter11_representation_geometry.exercises.part6_feature_manifolds.tests")
solutions = importlib.import_module("chapter11_representation_geometry.exercises.part6_feature_manifolds.solutions")
S = solutions


def _cyclic_sin_cos_swapped(indices, period):
    """Wrong: (sin, cos) instead of (cos, sin)."""
    return S.cyclic_coordinates(indices, period).flip(-1)


def _pca_columns_of_vh(points, rank=2):
    """Wrong: takes columns of Vh (rows of V^T transposed) as the directions."""
    center = points.mean(0)
    _, _, Vh = t.linalg.svd(points - center, full_matrices=False)
    return center, Vh.T[:rank]


def _distances_squared(points):
    """Wrong: squared distances."""
    return (points[:, None, :] - points[None, :, :]).pow(2).sum(-1)


def _stress_normalised_by_view(full, view):
    """Wrong: divides by the view's distances, not the full space's."""
    i, j = t.triu_indices(len(full), len(full), offset=1)
    return ((full[i, j] - view[i, j]).pow(2).sum() / view[i, j].pow(2).sum()).sqrt().item()


def _neighbors_including_self(distances, labels, period):
    """Wrong: the point itself takes one of its two neighbour slots."""
    hits = []
    for row, label in enumerate(labels.tolist()):
        nearest = distances[row].argsort(stable=True).tolist()[:2]
        wanted = {(label - 1) % period, (label + 1) % period}
        hits += [int(labels[j]) in wanted for j in nearest]
    return sum(hits) / len(hits)


def _neighbors_unstable_ties(distances, labels, period):
    """Wrong: breaks ties in favour of the cyclic neighbours (manufactures the structure it tests)."""
    hits = []
    for row, label in enumerate(labels.tolist()):
        wanted = {(label - 1) % period, (label + 1) % period}
        key = [(distances[row, j].item(), 0 if int(labels[j]) in wanted else 1) for j in range(len(labels))]
        order = sorted((j for j in range(len(labels)) if j != row), key=lambda j: key[j])[:2]
        hits += [int(labels[j]) in wanted for j in order]
    return sum(hits) / len(hits)


def _clusters_raw_dot(W_dec, tau, chunk=4096):
    """Wrong: thresholds raw dot products, so decoder norms decide the edges."""
    return _components(W_dec.float() @ W_dec.float().T >= tau)


def _clusters_absolute_cosine(W_dec, tau, chunk=4096):
    """Wrong: |cosine|, so a latent and its negative are joined."""
    W = F.normalize(W_dec.float(), dim=-1)
    return _components((W @ W.T).abs() >= tau)


def _clusters_no_chaining(W_dec, tau, chunk=4096):
    """Wrong: groups each latent with its direct neighbours only (no connected components)."""
    W = F.normalize(W_dec.float(), dim=-1)
    adjacency = W @ W.T >= tau
    labels = t.full((len(W),), -1, dtype=t.long)
    next_id = 0
    for i in range(len(W)):
        if labels[i] >= 0:
            continue
        members = adjacency[i].nonzero().squeeze(-1)
        members = members[labels[members] < 0]
        labels[members] = next_id
        labels[i] = next_id
        next_id += 1
    return labels


def _components(adjacency):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    r, c = adjacency.nonzero(as_tuple=True)
    n = len(adjacency)
    _, labels = connected_components(coo_matrix((t.ones(len(r)).numpy(), (r.numpy(), c.numpy())), shape=(n, n)), directed=False)
    return t.as_tensor(labels, dtype=t.long)


def _reconstruction_with_bias(acts, sae, cluster):
    """Wrong: adds the decoder bias."""
    return acts @ sae.W_dec[cluster] + sae.b_dec


def _separability_no_rotation(points, n_angles=36, bins=12):
    """Wrong: mutual information of the given axes only, without minimising over rotations."""
    return S.separability_score(points, n_angles=1, bins=bins)


def _ridge_penalised_intercept(X, Y, lam):
    """Wrong: appends a column of ones and penalises it like any other weight."""
    Xb = t.cat([X, t.ones(len(X), 1, dtype=X.dtype)], dim=1)
    wb = t.linalg.solve(Xb.T @ Xb + lam * t.eye(Xb.shape[1], dtype=X.dtype), Xb.T @ Y)
    return wb[:-1], wb[-1]


def _ridge_uncentred_features(X, Y, lam):
    """Wrong: centres the targets but not the features."""
    y_mean = Y.mean(0)
    n, d = X.shape
    if n < d:
        w = X.T @ t.linalg.solve(X @ X.T + lam * t.eye(n, dtype=X.dtype), Y - y_mean)
    else:
        w = t.linalg.solve(X.T @ X + lam * t.eye(d, dtype=X.dtype), X.T @ (Y - y_mean))
    return w, y_mean


def _r2_pooled_mean(pred, Y):
    """Wrong: one mean over every column."""
    return 1 - (pred - Y).pow(2).sum(0) / (Y - Y.mean()).pow(2).sum(0)


def _knn_including_self(dist_a, dist_b, k):
    """Wrong: the point counts as its own neighbour."""
    total = 0.0
    for i in range(len(dist_a)):
        a = dist_a[i].argsort(stable=True)[:k].tolist()
        b = dist_b[i].argsort(stable=True)[:k].tolist()
        total += len(set(a) & set(b)) / k
    return total / len(dist_a)


def _great_circle_degrees(lat1, lon1, lat2, lon2):
    """Wrong: forgets to convert degrees to radians."""
    lat1, lon1, lat2, lon2 = (x.double() for x in (lat1, lon1, lat2, lon2))
    a = ((lat2 - lat1) / 2).sin().pow(2) + lat1.cos() * lat2.cos() * ((lon2 - lon1) / 2).sin().pow(2)
    return 2 * 6371 * a.sqrt().clamp(max=1).asin()


CASES = [
    ("test_cyclic_coordinates", "cyclic_coordinates", _cyclic_sin_cos_swapped, "sin-cos-swapped"),
    ("test_pca_plane", "pca_plane", _pca_columns_of_vh, "columns-of-vh"),
    ("test_pairwise_distances", "pairwise_distances", _distances_squared, "squared"),
    ("test_distance_stress", "distance_stress", _stress_normalised_by_view, "view-normalised"),
    ("test_cyclic_neighbor_score", "cyclic_neighbor_score", _neighbors_including_self, "includes-self"),
    ("test_cyclic_neighbor_score", "cyclic_neighbor_score", _neighbors_unstable_ties, "ties-to-the-answer"),
    ("test_decoder_cosine_clusters", "decoder_cosine_clusters", _clusters_raw_dot, "raw-dot"),
    ("test_decoder_cosine_clusters", "decoder_cosine_clusters", _clusters_absolute_cosine, "absolute-cosine"),
    ("test_decoder_cosine_clusters", "decoder_cosine_clusters", _clusters_no_chaining, "no-chaining"),
    ("test_cluster_reconstruction", "cluster_reconstruction", _reconstruction_with_bias, "with-bias"),
    ("test_separability_score", "separability_score", _separability_no_rotation, "no-rotation"),
    ("test_ridge_probe", "ridge_probe", _ridge_penalised_intercept, "penalised-intercept"),
    ("test_ridge_probe", "ridge_probe", _ridge_uncentred_features, "uncentred-features"),
    ("test_r2_score", "r2_score", _r2_pooled_mean, "pooled-mean"),
    ("test_knn_overlap", "knn_overlap", _knn_including_self, "includes-self"),
    ("test_great_circle_km", "great_circle_km", _great_circle_degrees, "degrees"),
]


@pytest.mark.parametrize("test_name,name", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, name):
    getattr(tests, test_name)(getattr(solutions, name))


@pytest.mark.parametrize("test_name,name,wrong,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, name, wrong, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(wrong)
