"""Tests for [11.6] Feature Manifolds. Each test checks one function on a small case whose answer is known."""

import math

import torch as t


def done(name: str) -> None:
    print(f"All tests in {name} passed!")


def _close(actual, expected, atol=1e-6, message=""):
    actual = t.as_tensor(actual, dtype=t.float64)
    expected = t.as_tensor(expected, dtype=t.float64)
    assert actual.shape == expected.shape, f"{message} shape {tuple(actual.shape)}, expected {tuple(expected.shape)}"
    assert t.allclose(actual, expected, atol=atol), f"{message} got\n{actual}\nexpected\n{expected}"


# --- Part 1: rings, planes and the projection trap ------------------------------------------------------------------


def test_cyclic_coordinates(fn):
    _close(fn(t.arange(4), 4), [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], 1e-6, "period 4:")
    _close(fn(t.tensor([0, 7]), 7), [[1.0, 0.0], [1.0, 0.0]], 1e-6, "index P must equal index 0:")
    _close(fn(t.tensor([1.5]), 6), [[0.0, 1.0]], 1e-6, "real-valued index:")
    done("test_cyclic_coordinates")


def test_pca_plane(fn):
    u = t.tensor([[1.0, 1.0, 0.0], [1.0, -1.0, 1.0]], dtype=t.float64)
    u = u / u.norm(dim=1, keepdim=True)  # two orthonormal directions, not along the axes
    coefficients = t.tensor([[2.0, 0.0], [-2.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=t.float64)
    h = coefficients @ u + t.tensor([0.0, 0.0, 7.0], dtype=t.float64)
    center, basis = fn(h, 2)
    _close(center, [0.0, 0.0, 7.0], 1e-9, "center:")
    assert basis.shape == (2, 3), f"basis should have shape (rank, d) = (2, 3), got {tuple(basis.shape)}"
    signs = (basis * u).sum(1).sign()[:, None]
    _close(basis * signs, u, 1e-9, "basis rows (up to sign), largest variance first:")
    center, basis = fn(h, 1)
    assert basis.shape == (1, 3)
    done("test_pca_plane")


def test_pairwise_distances(fn):
    h = t.tensor([[0.0, 0.0], [3.0, 4.0], [3.0, 0.0]], dtype=t.float64)
    _close(fn(h), [[0.0, 5.0, 3.0], [5.0, 0.0, 4.0], [3.0, 4.0, 0.0]], 1e-9)
    done("test_pairwise_distances")


def test_distance_stress(fn):
    d = t.tensor([[0.0, 2.0, 4.0], [2.0, 0.0, 2.0], [4.0, 2.0, 0.0]], dtype=t.float64)
    assert abs(float(fn(d, d))) < 1e-9, "identical distances should have stress 0"
    assert abs(float(fn(d, d / 2)) - 0.5) < 1e-9, "halving every distance should give stress 0.5"
    projected = d.clone()
    projected[0, 2] = projected[2, 0] = 2.0
    # only the pair (0, 2) changed, by 2, out of sum of squares 4 + 16 + 4 = 24 over unordered pairs
    assert abs(float(fn(d, projected)) - math.sqrt(4 / 24)) < 1e-9, "count each unordered pair once"
    done("test_distance_stress")


def test_cyclic_neighbor_score(fn):
    # the vertices of a square: adjacent vertices are nearest, diagonals farther
    d = t.tensor([[0.0, 1.0, 2.0, 1.0], [1.0, 0.0, 1.0, 2.0], [2.0, 1.0, 0.0, 1.0], [1.0, 2.0, 1.0, 0.0]])
    assert float(fn(d, t.arange(4), 4)) == 1.0
    assert float(fn(d, t.tensor([0, 2, 1, 3]), 4)) == 0.5
    # five points on a line, labelled in order on a 5-cycle: the two ends are cyclic neighbours (4 -> 0) but far apart
    line = t.arange(5.0)
    d = (line[:, None] - line[None, :]).abs()
    assert abs(float(fn(d, t.arange(5), 5)) - 0.8) < 1e-9, "a line labelled 0..4 scores 8/10 on a 5-cycle"
    # all distances tied: ties go to the lowest row index, never to the answer
    tied = 1.0 - t.eye(7)
    assert abs(float(fn(tied, t.arange(7), 7)) - 5 / 14) < 1e-9, "break ties by row order (stable sort)"
    done("test_cyclic_neighbor_score")


# --- Part 2: find a circle you didn't plant ------------------------------------------------------------------------


def planted_dictionary(seed: int = 0):
    """60 unit-ish directions in 32 dims: a 5-latent group, a 3-latent group, an antipodal pair and 50 loners."""
    g = t.Generator().manual_seed(seed)
    d = 32
    loners = t.nn.functional.normalize(t.randn(50, d, generator=g), dim=-1)
    centre_a = t.nn.functional.normalize(t.randn(d, generator=g), dim=0)
    centre_b = t.nn.functional.normalize(t.randn(d, generator=g), dim=0)
    group_a = t.nn.functional.normalize(centre_a + 0.08 * t.randn(5, d, generator=g), dim=-1)
    group_b = t.nn.functional.normalize(centre_b + 0.08 * t.randn(3, d, generator=g), dim=-1)
    pair = t.nn.functional.normalize(t.randn(1, d, generator=g), dim=-1)
    W = t.cat([group_a, loners[:25], group_b, pair, -pair, loners[25:]])
    scales = 0.2 + 3 * t.rand(len(W), 1, generator=g)  # decoder rows needn't be unit norm
    return W * scales


def test_decoder_cosine_clusters(fn):
    W = planted_dictionary()
    labels = fn(W, 0.7)
    labels = t.as_tensor(labels)
    assert labels.shape == (len(W),), f"return one cluster id per latent, shape ({len(W)},), got {tuple(labels.shape)}"
    group_a, group_b, pair = list(range(5)), list(range(30, 33)), [33, 34]
    assert len(set(labels[group_a].tolist())) == 1, "the five planted latents should share one cluster"
    assert len(set(labels[group_b].tolist())) == 1, "the three planted latents should share one cluster"
    assert labels[0] != labels[30], "the two planted groups are different clusters"
    assert labels[33] != labels[34], "a latent and its negative point opposite ways: cosine -1, not a cluster"
    sizes = t.bincount(labels)
    assert (sizes > 1).sum() == 2, f"exactly two clusters have more than one latent, got sizes {sizes.tolist()}"
    # chains: a~b and b~c join a and c even when cos(a, c) < tau
    chain = t.tensor([[1.0, 0.0], [math.cos(0.5), math.sin(0.5)], [math.cos(1.0), math.sin(1.0)]])
    chain_labels = t.as_tensor(fn(chain, math.cos(0.6)))
    assert len(set(chain_labels.tolist())) == 1, "clusters are connected components of the graph, so chains join"
    done("test_decoder_cosine_clusters")


class _TinySAE:
    def __init__(self):
        g = t.Generator().manual_seed(1)
        self.W_dec = t.randn(6, 4, generator=g)
        self.b_dec = t.randn(4, generator=g)


def test_cluster_reconstruction(fn):
    sae = _TinySAE()
    acts = t.tensor([[1.0, 0.0], [2.0, 3.0]])
    cluster = t.tensor([1, 4])
    expected = acts @ sae.W_dec[cluster]
    _close(fn(acts, sae, cluster), expected, 1e-5, "reconstruction from the cluster's latents only (no b_dec):")
    done("test_cluster_reconstruction")


def planted_two_axes(n: int = 3000, seed: int = 0, angle: float = 0.7):
    """Two independent one-dimensional features, rotated so that neither lies along x or y."""
    g = t.Generator().manual_seed(seed)
    points = t.stack([t.rand(n, generator=g) * 2 - 1, t.randn(n, generator=g) * 0.5], 1)
    rotation = t.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    return points @ rotation.T


def planted_ring(n: int = 3000, seed: int = 0):
    g = t.Generator().manual_seed(seed)
    theta = 2 * math.pi * t.rand(n, generator=g)
    radius = 1 + 0.05 * t.randn(n, generator=g)
    return t.stack([radius * theta.cos(), radius * theta.sin()], 1)


def test_separability_score(fn):
    axes = float(fn(planted_two_axes()))
    ring = float(fn(planted_ring()))
    assert axes < 0.1, f"two independent features (rotated) should score near 0, got {axes:.3f}"
    assert ring > 0.4, f"a ring can't be split into two independent features at any angle; got {ring:.3f}"
    assert abs(float(fn(planted_two_axes(angle=0.0))) - axes) < 0.05, "the score shouldn't depend on the rotation"
    done("test_separability_score")


def test_sae_acts_for_tokens(fn, model, sae):
    tokens = model.to_tokens(["The meeting is on Monday", "Back in March, it rained"])
    latents = t.tensor([0, 5, 17, 1000])
    acts = fn(model, sae, tokens, latents)
    assert acts.shape == (tokens.numel(), len(latents)), f"expected shape {(tokens.numel(), len(latents))}"
    _, cache = model.run_with_cache(tokens, names_filter=sae.hook_name)
    x = cache[sae.hook_name].flatten(0, 1)
    expected = t.relu((x - sae.b_dec) @ sae.W_enc[:, latents.to(x.device)] + sae.b_enc[latents.to(x.device)])
    _close(acts.float().cpu(), expected.float().cpu(), 1e-3, "activations:")
    done("test_sae_acts_for_tokens")


# --- Part 3: space and time in Mistral -----------------------------------------------------------------------------


def test_collect_last_token_resid(fn, model, tokenizer):
    prompts = ["Paris", "Ouagadougou", "Isaac Newton"]
    acts = fn(model, tokenizer, prompts, batch_size=2)
    n_layers = model.config.num_hidden_layers
    assert acts.shape == (3, n_layers + 1, model.config.hidden_size), f"got {tuple(acts.shape)}"
    for i, prompt in enumerate(prompts):
        encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
        with t.inference_mode():
            hidden = model(**encoded, output_hidden_states=True).hidden_states
        # the last hidden state is after the final norm; compare the residual stream before it
        expected = t.stack([h[0, -1] for h in hidden[:-1]]).float().cpu()
        got = acts[i, :-1].float()
        relative = ((got - expected).norm(dim=-1) / expected.norm(dim=-1)).max().item()
        assert relative < 0.05, (
            f"prompt {prompt!r}: the last position differs from a run of the prompt alone by {relative:.1%} "
            "(use the last position with left padding, and every hidden state)"
        )
    done("test_collect_last_token_resid")


def test_ridge_probe(fn):
    g = t.Generator().manual_seed(0)
    X = t.randn(200, 5, generator=g, dtype=t.float64)
    true_w = t.tensor([[1.0, -2.0], [0.0, 0.5], [3.0, 0.0], [0.0, 0.0], [-1.0, 1.0]], dtype=t.float64)
    Y = X @ true_w + t.tensor([4.0, -7.0], dtype=t.float64)
    w, b = fn(X, Y, 1e-8)
    _close(w, true_w, 1e-5, "with lam ~ 0, ridge is least squares:")
    _close(b, [4.0, -7.0], 1e-5, "intercept (don't penalise it):")
    w_big, b_big = fn(X + 10.0, Y, 1e8)
    assert w_big.abs().max() < 1e-3, "a huge penalty shrinks the weights to zero"
    _close(b_big, Y.mean(0), 1e-2, "... and leaves the intercept at the targets' mean, even when X isn't centred:")
    w1, _ = fn(X, Y[:, 0], 1.0)
    assert w1.shape == (5,), "a 1-d target gives a 1-d weight vector"
    # wide data (more features than examples), as on Mistral
    Xw = t.randn(20, 100, generator=g, dtype=t.float64)
    yw = Xw[:, :3].sum(1, keepdim=True)
    ww, bw = fn(Xw, yw, 10.0)
    lam = 10.0
    Xc = Xw - Xw.mean(0)
    primal = t.linalg.solve(Xc.T @ Xc + lam * t.eye(100, dtype=t.float64), Xc.T @ (yw - yw.mean(0)))
    _close(ww, primal, 1e-6, "wide data: same as the closed-form solution (X^T X + lam I)^-1 X^T y on centred data:")
    done("test_ridge_probe")


def test_r2_score(fn):
    y = t.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    _close(fn(y, y), [1.0, 1.0], 1e-6, "perfect predictions:")
    _close(fn(y.mean(0).expand_as(y), y), [0.0, 0.0], 1e-6, "predicting the mean of y:")
    pred = y.clone()
    pred[:, 1] = 25.0 - (y[:, 1] - 25.0)  # flipped
    _close(fn(pred, y), [1.0, -3.0], 1e-6, "R^2 is per column and can be negative:")
    _close(fn(y[:, 0], y[:, 0]), 1.0, 1e-6, "1-d inputs give a scalar")
    done("test_r2_score")


# --- Part 4: manifold or lookup? -----------------------------------------------------------------------------------


def test_knn_overlap(fn):
    x = t.tensor([0.0, 1.0, 3.0, 7.0, 15.0])
    d = (x[:, None] - x[None, :]).abs()
    assert abs(float(fn(d, d, 2)) - 1.0) < 1e-9, "identical distances overlap fully"
    reversed_ = (x.flip(0)[:, None] - x.flip(0)[None, :]).abs()
    # nearest-neighbour sets of a line and its mirror image, point for point
    expected = 0.0
    for i in range(5):
        a = set([j for j in d[i].argsort(stable=True).tolist() if j != i][:2])
        b = set([j for j in reversed_[i].argsort(stable=True).tolist() if j != i][:2])
        expected += len(a & b) / 2
    assert abs(float(fn(d, reversed_, 2)) - expected / 5) < 1e-9
    tied = 1.0 - t.eye(5)
    assert abs(float(fn(d, tied, 1)) - 0.4) < 1e-9, "ties go to the lowest row index; never count a point as its own neighbour"
    done("test_knn_overlap")


# --- Bonus ---------------------------------------------------------------------------------------------------------


def test_great_circle_km(fn):
    lat = t.tensor([0.0, 0.0, 90.0, 51.5074])
    lon = t.tensor([0.0, 0.0, 0.0, -0.1278])
    lat2 = t.tensor([0.0, 0.0, -90.0, 48.8566])
    lon2 = t.tensor([90.0, 180.0, 0.0, 2.3522])
    out = fn(lat, lon, lat2, lon2)
    quarter = 6371 * math.pi / 2
    _close(out[:3], [quarter, 2 * quarter, 2 * quarter], 1e-3, "quarter and half circumferences:")
    assert abs(float(out[3]) - 343.5) < 1.0, f"London to Paris is about 343.5 km, got {float(out[3]):.1f}"
    done("test_great_circle_km")
