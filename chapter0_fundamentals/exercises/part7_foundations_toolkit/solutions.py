# %%


import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from jaxtyping import Float
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from torch import Tensor

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

# Make sure exercises are in the path
chapter = "chapter0_fundamentals"
section = "part7_foundations_toolkit"
root_dir = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / chapter).exists())
exercises_dir = root_dir / chapter / "exercises"
section_dir = exercises_dir / section
if str(exercises_dir) not in sys.path:
    sys.path.append(str(exercises_dir))

import part7_foundations_toolkit.tests as tests
import part7_foundations_toolkit.utils as utils

t.set_default_dtype(t.float64)

MAIN = __name__ == "__main__"

# %%

if MAIN:
    gpt2, tokenizer = utils.load_gpt2(device)
    
    PARAGRAPH = (
        "The keeper of the lighthouse climbed the hundred and twelve steps every evening, carrying a can of oil in one hand and a "
        "lantern in the other. By the time he reached the top, the sun had usually slipped behind the headland, and the sea below "
        "had turned the colour of slate. He trimmed the wick, wiped the great lens with a soft cloth, and lit the flame, which "
        "the glass bent into a single white beam that swept across the water once every ten seconds. Ships passing in the night "
        "relied on that beam to tell them where the rocks were, though few of the sailors ever learned the keeper's name. On clear "
        "nights he sat by the window with a cup of tea and a book, glancing up whenever the light came round, and on foggy nights "
        "he rang the bell by the door until the mist began to lift."
    )
    RANDOM_HEX = utils.random_hex(len(PARAGRAPH))
    
    compression = {}
    for name, text in {"English paragraph": PARAGRAPH, "random hex (control)": RANDOM_HEX}.items():
        compression[name] = (utils.gpt2_bits_per_byte(gpt2, tokenizer, text), utils.gzip_bits_per_byte(text))
        print(f"{name:21s} GPT-2: {compression[name][0]:.2f} bits/byte   gzip: {compression[name][1]:.2f} bits/byte")
    utils.plot_compression(compression)

# %%

if MAIN:
    P = t.tensor([0.9, 0.1])  # how often it is sunny, rainy
    Q = t.tensor([0.5, 0.5])  # the forecaster who always says 50/50
    
    entropy = -t.special.xlogy(P, P).sum()
    cross_entropy = -t.special.xlogy(P, Q).sum()
    print(f"H(P) = {entropy:.6f}   H(P, Q) = {cross_entropy:.6f}   difference = {cross_entropy - entropy:.6f}")
    
    fwd_terms = t.special.xlogy(P, P) - t.special.xlogy(P, Q)  # each outcome's share of KL(P || Q)
    rev_terms = t.special.xlogy(Q, Q) - t.special.xlogy(Q, P)  # each outcome's share of KL(Q || P)
    utils.plot_kl_weather(P, Q, fwd_terms, rev_terms)

# %%

def kl_divergence(p: Float[Tensor, "... n"], q: Float[Tensor, "... n"]) -> Float[Tensor, "..."]:
    """KL(p || q) in nats, summed over the last dimension. p and q are probability vectors."""
    return (t.special.xlogy(p, p) - t.special.xlogy(p, q)).sum(-1)


if MAIN:
    tests.test_kl_divergence(kl_divergence)

# %%

if MAIN:
    TOKENS = [" Paris", " France", " the", " Europe", " a"]
    p_final = t.tensor([0.85, 0.10, 0.03, 0.01, 0.01])
    lens_a = t.full((5,), 0.2)
    lens_b = t.tensor([0.98, 1e-8, 0.01, 0.005, 0.005])
    lens_b = lens_b / lens_b.sum()
    
    lens_kl = {}
    for name, lens in [("A", lens_a), ("B", lens_b)]:
        lens_kl[(name, "fwd")] = kl_divergence(p_final, lens).item()
        lens_kl[(name, "rev")] = kl_divergence(lens, p_final).item()
        print(
            f"lens {name}: KL(final || lens) = {lens_kl[(name, 'fwd')]:.2f}, KL(lens || final) = {lens_kl[(name, 'rev')]:.2f}"
        )
    utils.plot_kl_lens(TOKENS, p_final, lens_a, lens_b, lens_kl)

# %%

if MAIN:
    my_text = "Le gardien du phare montait chaque soir les cent douze marches, une boîte d'huile dans une main et une lanterne dans l'autre."
    
    print(f"GPT-2: {utils.gpt2_bits_per_byte(gpt2, tokenizer, my_text):.2f} bits/byte   gzip: {utils.gzip_bits_per_byte(my_text):.2f} bits/byte")

# %%

if MAIN:
    points = t.tensor([[0.0, 0.0], [2.0, 1.0], [4.0, 3.0], [6.0, 4.0]])
    centred = points - points.mean(0)
    covariance = centred.T @ centred / (len(points) - 1)
    eigenvalues, eigenvectors = t.linalg.eigh(covariance)  # in increasing order
    
    print("covariance matrix:")
    print(covariance)
    print(f"eigenvalues: {eigenvalues[1]:.3f} (along the line) and {eigenvalues[0]:.3f} (across it)")
    print(f"share of the spread along the line: {eigenvalues[1] / eigenvalues.sum():.1%}")

# %%

def pca_svd(
    X: Float[Tensor, "n d"], k: int
) -> tuple[Float[Tensor, "k d"], Float[Tensor, " k"], Float[Tensor, "n k"]]:
    """Top-k principal components of X: (components, explained-variance ratios, projections of the centred data)."""
    centred = X - X.mean(0)
    _, S, Vh = t.linalg.svd(centred, full_matrices=False)
    variances = S**2 / (len(X) - 1)
    components = Vh[:k]
    return components, variances[:k] / variances.sum(), centred @ components.T


if MAIN:
    tests.test_pca_svd(pca_svd)

# %%

if MAIN:
    X_hidden, y_hidden = utils.hidden_label_dataset()
    components, ratios, projections = pca_svd(t.tensor(X_hidden), 5)
    proj = projections.numpy()
    train, test = slice(0, 200), slice(200, 400)
    
    print("share of the variance kept by each component:", np.round(ratios.numpy(), 3))
    for name, column in (("first", 0), ("last", -1)):
        feature = proj[:, [column]]
        probe = LogisticRegression().fit(feature[train], y_hidden[train])
        print(f"probe on the {name} component alone: held-out accuracy {probe.score(feature[test], y_hidden[test]):.1%}")
    probe = LogisticRegression().fit(X_hidden[train], y_hidden[train])
    print(f"probe on all five original coordinates: held-out accuracy {probe.score(X_hidden[test], y_hidden[test]):.1%}")
    utils.plot_pca_trap(X_hidden, y_hidden, proj, ratios.numpy())

# %%

def effective_rank(X: Float[Tensor, "n d"]) -> Float[Tensor, ""]:
    """exp(entropy) of the normalised variances along the principal directions of X."""
    singular_values = t.linalg.svdvals(X - X.mean(0))
    p = singular_values**2 / (singular_values**2).sum()
    return t.exp(-t.special.xlogy(p, p).sum())


if MAIN:
    tests.test_effective_rank(effective_rank)

# %%

if MAIN:
    rng = np.random.default_rng(0)
    cloud = t.tensor(rng.normal(size=(500, 2)) @ np.array([[3.0, 1.5], [0.0, 0.5]]))  # a long, thin, tilted cloud
    centred = cloud - cloud.mean(0)
    cov = centred.T @ centred / (len(cloud) - 1)
    eigenvalues, eigenvectors = t.linalg.eigh(cov)
    whitened = centred @ eigenvectors / eigenvalues.sqrt()  # rotate to the principal directions, then equalise them
    
    print("covariance before:")
    print(cov.numpy().round(2))
    print("covariance after whitening:")
    print((whitened.T @ whitened / (len(cloud) - 1)).numpy().round(2))

# %%

if MAIN:
    noise = t.tensor(np.random.default_rng(0).normal(size=(200, 512)))
    print(f"effective rank of 200 samples of 512-d noise: {effective_rank(noise):.1f}")
    print(f"effective rank of the first 100 of them:      {effective_rank(noise[:100]):.1f}")

# %%

if MAIN:
    structured = utils.correlated_features()
    shuffled = np.stack([np.random.default_rng(i).permutation(structured[:, i]) for i in range(structured.shape[1])], axis=1)
    
    spectra = {}
    for name, data in (("structured", structured), ("each feature shuffled", shuffled)):
        data = t.tensor(data)
        spectra[name] = t.linalg.svdvals(data - data.mean(0)).numpy() ** 2
        print(f"{name:22s} effective rank {effective_rank(data):.1f} of 64")
    utils.plot_scree(spectra, "Shuffling each feature flattens the spectrum")

# %%

if MAIN:
    def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
        """Linear CKA between two (n, d) feature matrices for the same n examples."""
        X, Y = X - X.mean(0), Y - Y.mean(0)
        return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))
    
    
    n = 1024
    rng = np.random.default_rng(0)
    print(f"{'features d':>10}  {'CKA of two unrelated noise matrices':>36}  {'d / (d + n)':>11}")
    for d in (16, 256, 4096, 16384):
        print(f"{d:>10}  {linear_cka(rng.normal(size=(n, d)), rng.normal(size=(n, d))):>36.3f}  {d / (d + n):>11.3f}")

# %%

if MAIN:
    X3, y3 = utils.three_clusters()
    Z30 = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X3)
    size_data, gap_data = utils.cluster_stats(X3, y3)
    size_30, gap_30 = utils.cluster_stats(Z30, y3)
    print(f"in the data:        radius A/B = {size_data:.2f}, gap(B, C) / gap(A, B) = {gap_data:.2f}")
    print(f"t-SNE (perplexity 30): radius A/B = {size_30:.2f}, gap(B, C) / gap(A, B) = {gap_30:.2f}")
    utils.plot_three_clusters(X3, Z30, y3, perp=30)

# %%

def conditional_neighbour_probs(X: Float[Tensor, "n d"], sigmas: Float[Tensor, " n"]) -> Float[Tensor, "n n"]:
    """P[i, j] = p(j | i): the probability that point i picks j as its neighbour, using a Gaussian of
    width sigmas[i] centred on x_i. The diagonal is zero and every row sums to one."""
    sq_dists = t.cdist(X, X).pow(2)
    logits = -sq_dists / (2 * sigmas[:, None] ** 2)
    logits.fill_diagonal_(-math.inf)
    return logits.softmax(dim=-1)


if MAIN:
    tests.test_conditional_neighbour_probs(conditional_neighbour_probs)

# %%

if MAIN:
    sigmas = utils.sigmas_for_perplexity(t.tensor(X3), 30.0, conditional_neighbour_probs)
    for k, name in enumerate(utils.CLUSTER_NAMES):
        print(f"cluster {name}: median sigma = {sigmas[t.tensor(y3 == k)].median():.3f}")

# %%

if MAIN:
    noise_50d = np.random.default_rng(1).normal(size=(300, 50))
    noise_maps = {
        f"perplexity {perp:g}": TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(noise_50d)
        for perp in (2.0, 30.0, 100.0)
    }
    utils.plot_tsne_maps(noise_maps, "300 points of 50-dimensional Gaussian noise (there are no clusters)")

# %%

def fuzzy_memberships(X: Float[Tensor, "n d"], k: int) -> Float[Tensor, "n n"]:
    """UMAP's symmetric fuzzy membership matrix from each point's k nearest neighbours."""
    n = len(X)
    dists = t.cdist(X, X)
    dists.fill_diagonal_(math.inf)  # a point is not its own neighbour
    knn_dists, knn_idx = dists.topk(k, largest=False)
    rhos = knn_dists[:, 0]
    sigmas = utils.umap_sigmas(knn_dists, rhos, math.log2(k))
    strengths = t.exp(-(knn_dists - rhos[:, None]).clamp(min=0) / sigmas[:, None])
    directed = t.zeros(n, n, dtype=X.dtype)
    directed.scatter_(1, knn_idx, strengths)
    return directed + directed.T - directed * directed.T


if MAIN:
    tests.test_fuzzy_memberships(fuzzy_memberships)

# %%

if MAIN:
    W = fuzzy_memberships(t.tensor(X3), 15)
    nearest_neighbour_strength = t.stack([W[i][W[i] > 0].max() for i in range(len(W))])
    print(f"memberships: {(W > 0).sum().item() // 2} edges among {len(W)} points")
    print(f"smallest, over all points, of the strongest membership: {nearest_neighbour_strength.min():.2f}")
    for k, name in enumerate(utils.CLUSTER_NAMES):
        print(f"cluster {name}: median total membership per point = {W[t.tensor(y3 == k)].sum(-1).median():.2f}")

# %%

if MAIN:
    K = 10
    Z5 = TSNE(n_components=2, perplexity=5, init="pca", random_state=0).fit_transform(X3)
    Z100 = TSNE(n_components=2, perplexity=100, init="pca", random_state=0).fit_transform(X3)
    unrelated_map = Z30[np.random.default_rng(1).permutation(len(Z30))]  # same layout, points shuffled
    
    print(f"chance level k / (n - 1) = {K / (len(X3) - 1):.3f}")
    for name, Z in (("t-SNE, perplexity 5", Z5), ("t-SNE, perplexity 30", Z30), ("t-SNE, perplexity 100", Z100), ("shuffled map (control)", unrelated_map)):
        print(f"{name:24s} keeps {utils.knn_overlap(X3, Z, K):.2f} of each point's {K} nearest neighbours")

# %%

if MAIN:
    size_100, _ = utils.cluster_stats(Z100, y3)
    utils.plot_signature(
        lens_kl,
        compression,
        {"the data": size_data, "t-SNE\nperplexity 30": size_30, "t-SNE\nperplexity 100": size_100},
    )

# %%

if MAIN:
    perp = 100
    Z = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(X3)
    widths = utils.sigmas_for_perplexity(t.tensor(X3), float(perp), conditional_neighbour_probs)
    print("median sigma per cluster:", [round(widths[t.tensor(y3 == k)].median().item(), 3) for k in range(3)])
    utils.plot_three_clusters(X3, Z, y3, perp=perp)

# %%
