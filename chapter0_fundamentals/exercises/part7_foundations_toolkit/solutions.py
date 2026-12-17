# %%


import math
import sys
from pathlib import Path
from typing import Callable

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
    train, test = slice(0, 200), slice(200, 400)
    X_t = t.tensor(X_hidden)
    # Fit PCA on the training rows only, then project every row with those components, so the held-out rows stay unseen.
    components, ratios, _ = pca_svd(X_t[train], 5)
    proj = ((X_t - X_t[train].mean(0)) @ components.T).numpy()
    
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
    Z15 = TSNE(n_components=2, perplexity=15, init="pca", random_state=0).fit_transform(X3)
    unrelated_map = Z30[np.random.default_rng(1).permutation(len(Z30))]  # same layout, points shuffled
    
    print(f"chance level k / (n - 1) = {K / (len(X3) - 1):.3f}")
    for name, Z in (("t-SNE, perplexity 5", Z5), ("t-SNE, perplexity 15", Z15), ("t-SNE, perplexity 30", Z30), ("shuffled map (control)", unrelated_map)):
        print(f"{name:24s} keeps {utils.knn_overlap(X3, Z, K):.2f} of each point's {K} nearest neighbours")

# %%

if MAIN:
    if "lens_kl" not in globals() or "compression" not in globals():  # Part 1 was skipped: recompute its two results
        lens_kl, compression = utils.part1_results(device)
    
    X_equal, y_equal = utils.three_clusters(spread_b=1.0)  # the control: B is as spread out as A
    Z_equal = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X_equal)
    size_equal_data, _ = utils.cluster_stats(X_equal, y_equal)
    size_equal_30, _ = utils.cluster_stats(Z_equal, y_equal)
    print(f"A/B radius ratio, spreads 1.0 and 0.1: data {size_data:.2f}, t-SNE {size_30:.2f}")
    print(f"A/B radius ratio, spreads 1.0 and 1.0: data {size_equal_data:.2f}, t-SNE {size_equal_30:.2f}")
    utils.plot_signature(
        lens_kl,
        compression,
        {"A and B differ in spread": (size_data, size_30), "control: equal spreads": (size_equal_data, size_equal_30)},
    )

# %%

if MAIN:
    for perp in (5, 10, 50):
        Z = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(X3)
        widths = utils.sigmas_for_perplexity(t.tensor(X3), float(perp), conditional_neighbour_probs)
        medians = [round(widths[t.tensor(y3 == k)].median().item(), 3) for k in range(3)]
        print(f"perplexity {perp:>3}: radius A/B = {utils.cluster_stats(Z, y3)[0]:.2f}, median sigma per cluster {medians}")
    utils.plot_three_clusters(X3, Z, y3, perp=perp)  # the map for the last perplexity in the loop

# %%

if MAIN:
    for seed in range(3):
        train_acc, test_acc = utils.shuffled_label_probe(n_train=200, d=512, seed=seed)
        print(f"seed {seed}: train accuracy {train_acc:.2f}, held-out accuracy {test_acc:.2f}")

# %%

if MAIN:
    x3, y3_line = t.tensor([0.0, 1.0, 2.0]), t.tensor([1.0, 3.0, 2.0])
    slope = ((x3 - x3.mean()) * (y3_line - y3_line.mean())).sum() / ((x3 - x3.mean()) ** 2).sum()
    intercept = y3_line.mean() - slope * x3.mean()
    fitted = intercept + slope * x3
    residual = y3_line - fitted
    print(f"slope {slope:.2f}, intercept {intercept:.2f}")
    print(f"fitted values {fitted.numpy()}, residual {residual.numpy()}")
    print(f"residual dot the all-ones column: {residual.sum():.2f}   residual dot x: {residual @ x3:.2f}")

# %%

def ridge_fit(X: Float[Tensor, "n d"], y: Float[Tensor, " n"], lam: float) -> tuple[Float[Tensor, " d"], Float[Tensor, ""]]:
    """Ridge regression in closed form, with an unpenalised intercept. Returns (weights, intercept)."""
    x_mean, y_mean = X.mean(0), y.mean()
    X_c = X - x_mean
    w = t.linalg.solve(X_c.T @ X_c + lam * t.eye(X.shape[1]), X_c.T @ (y - y_mean))
    return w, y_mean - x_mean @ w


if MAIN:
    tests.test_ridge_fit(ridge_fit)

# %%

if MAIN:
    def probe_accuracies(n_train: int, d: int, lam: float, shuffle: bool, seed: int = 0) -> tuple[float, float, float]:
        """(weight norm, train accuracy, test accuracy) of a ridge probe on labels in {-1, +1}."""
        X_tr, y_tr, X_te, y_te = (t.tensor(a) for a in utils.probe_split(n_train, d, shuffle, seed))
        w, b = ridge_fit(X_tr, y_tr, lam)
        return w.norm().item(), ((X_tr @ w + b).sign() == y_tr).double().mean().item(), ((X_te @ w + b).sign() == y_te).double().mean().item()
    
    
    print(f"{'lambda':>8}  {'weight norm':>11}  {'real: train':>11} {'test':>5}  {'shuffled: train':>15} {'test':>5}")
    for lam in (0.01, 1, 100, 1e3, 1e4, 1e6):
        norm, real_train, real_test = probe_accuracies(100, 150, lam, shuffle=False)
        _, shuf_train, shuf_test = probe_accuracies(100, 150, lam, shuffle=True)
        print(f"{lam:>8g}  {norm:>11.4f}  {real_train:>11.2f} {real_test:>5.2f}  {shuf_train:>15.2f} {shuf_test:>5.2f}")

# %%

if MAIN:
    ns = [25, 50, 100, 400, 800, 1600]
    results = {name: [] for name in ("real labels, train", "real labels, test", "shuffled labels, train", "shuffled labels, test (the control)")}
    for n in ns:
        _, real_train, real_test = probe_accuracies(n, 150, 10.0, shuffle=False)
        _, shuf_train, shuf_test = probe_accuracies(n, 150, 10.0, shuffle=True)
        for key, value in zip(results, (real_train, real_test, shuf_train, shuf_test)):
            results[key].append(value)
        print(f"{n:>5} training examples: real labels train {real_train:.2f} test {real_test:.2f}   shuffled labels train {shuf_train:.2f} test {shuf_test:.2f}")
    utils.plot_probe_vs_examples(ns, results, d=150)

# %%

if MAIN:
    X_probe, y_probe = utils.probe_task()
    five = [utils.probe_accuracy_for_split(X_probe, y_probe, seed) for seed in range(5)]
    print("held-out accuracy of five splits:", ", ".join(f"{a:.2f}" for a in five))

# %%

if MAIN:
    sample = np.array([3.0, 5.0, 8.0, 9.0, 14.0])
    demo_rng = np.random.default_rng(0)
    for _ in range(3):
        resample = demo_rng.choice(sample, size=len(sample), replace=True)
        print(f"resample {np.sort(resample)}  mean {resample.mean():.1f}")

# %%

def bootstrap_ci(x: np.ndarray, stat: Callable, n_boot: int, alpha: float, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile bootstrap interval for stat(x). `stat` maps an array of shape (n_boot, n) to shape (n_boot,)."""
    x = np.asarray(x)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    stats = stat(x[idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


if MAIN:
    tests.test_bootstrap_ci(bootstrap_ci)

# %%

if MAIN:
    forty = np.array([utils.probe_accuracy_for_split(X_probe, y_probe, seed) for seed in range(40)])
    boot_rng = np.random.default_rng(0)
    low, high = bootstrap_ci(forty, lambda a: a.mean(-1), n_boot=5000, alpha=0.05, rng=boot_rng)
    print(f"mean held-out accuracy over 40 splits: {forty.mean():.3f}, 95% bootstrap interval ({low:.3f}, {high:.3f})")
    print(f"the five splits from before: min {min(five):.2f}, max {max(five):.2f}; single splits over all 40: min {forty.min():.2f}, max {forty.max():.2f}")
    utils.plot_bootstrap_means(forty, forty[np.random.default_rng(1).integers(0, 40, size=(5000, 40))].mean(1), (low, high))

# %%

if MAIN:
    def bootstrap_coverage(n: int, n_sims: int, seed: int, with_replacement: bool = True, n_boot: int = 500) -> float:
        """Share of `n_sims` Normal samples of size `n` (true mean 0) whose 95% bootstrap interval contains 0."""
        rng = np.random.default_rng(seed)
        hits = 0
        for _ in range(n_sims):
            sample = rng.normal(size=n)
            if with_replacement:
                lo, hi = bootstrap_ci(sample, lambda a: a.mean(-1), n_boot, 0.05, rng)
            else:  # the control that should fail: every resample is the same values in a different order
                lo, hi = np.quantile(np.stack([rng.permutation(sample) for _ in range(50)]).mean(-1), [0.025, 0.975])
            hits += lo <= 0.0 <= hi
        return hits / n_sims
    
    
    n_sims = 1000
    with_replacement = bootstrap_coverage(50, n_sims, seed=0)
    without_replacement = bootstrap_coverage(50, n_sims, seed=0, with_replacement=False)
    print(f"n = 50, {n_sims} simulations: the interval contains the true mean {with_replacement:.1%} of the time")
    print(f"resampling without replacement (control): {without_replacement:.1%}")

# %%

if MAIN:
    from itertools import combinations
    
    pooled = np.array([9.0, 8.0, 7.0, 3.0, 4.0, 5.0])
    gaps = []
    for chosen in combinations(range(6), 3):
        first = pooled[list(chosen)]
        second = np.delete(pooled, chosen)
        gaps.append(first.mean() - second.mean())
    gaps = np.array(gaps)
    print(f"{len(gaps)} splits; the observed gap is {gaps[0]:.1f}")
    print(f"splits with |gap| >= 4: {(np.abs(gaps) >= 4).sum()}, so p = {(np.abs(gaps) >= 4).mean():.2f}")

# %%

def permutation_p_value(x: np.ndarray, y: np.ndarray, stat: Callable, n_perm: int, rng: np.random.Generator) -> float:
    """Two-sided permutation p-value, with the +1 correction, for stat(x, y)."""
    pooled = np.concatenate([x, y])
    observed = abs(stat(x, y))
    at_least_as_extreme = 0
    for _ in range(n_perm):
        shuffled = rng.permutation(pooled)
        at_least_as_extreme += abs(stat(shuffled[: len(x)], shuffled[len(x) :])) >= observed
    return (1 + at_least_as_extreme) / (n_perm + 1)


if MAIN:
    tests.test_permutation_p_value(permutation_p_value)

# %%

if MAIN:
    mean_gap = lambda a, b: a.mean() - b.mean()
    exp_rng = np.random.default_rng(0)
    null_ps = np.array([permutation_p_value(exp_rng.normal(size=15), exp_rng.normal(size=15), mean_gap, 199, exp_rng) for _ in range(300)])
    effect_ps = np.array([permutation_p_value(exp_rng.normal(1.0, 1.0, size=15), exp_rng.normal(size=15), mean_gap, 199, exp_rng) for _ in range(300)])
    print(f"no effect: {(null_ps <= 0.05).mean():.1%} of p-values at or below 0.05; smallest p-value {null_ps.min():.3f}")
    print(f"planted effect (one standard deviation): {(effect_ps <= 0.05).mean():.1%} at or below 0.05")
    utils.plot_p_values(null_ps, effect_ps)

# %%

if MAIN:
    data_rng = np.random.default_rng(3)
    x_mc, y_mc = data_rng.normal(0.7, 1.0, size=20), data_rng.normal(size=20)
    reference = permutation_p_value(x_mc, y_mc, mean_gap, 9999, np.random.default_rng(99))
    print(f"one comparison, p estimated with 9,999 shuffles: {reference:.4f}")
    print(f"{'shuffles':>9}  {'mean of 20 estimates':>20}  {'spread (std)':>12}  {'sqrt(p(1-p)/N)':>14}")
    for n_perm in (99, 999, 9999):
        repeats = [permutation_p_value(x_mc, y_mc, mean_gap, n_perm, np.random.default_rng(seed)) for seed in range(20)]
        print(f"{n_perm:>9}  {np.mean(repeats):>20.4f}  {np.std(repeats, ddof=1):>12.4f}  {np.sqrt(reference * (1 - reference) / n_perm):>14.4f}")

# %%

if MAIN:
    m_tests = 20
    mt_rng = np.random.default_rng(7)
    mt_ps = np.array([permutation_p_value(mt_rng.normal(size=20), mt_rng.normal(size=20), mean_gap, 499, mt_rng) for _ in range(m_tests)])
    print(f"{m_tests} metrics, no real effect in any of them: {(mt_ps <= 0.05).sum()} with p <= 0.05; smallest p-value {mt_ps.min():.3f}")
    print(f"Bonferroni threshold 0.05 / {m_tests} = {0.05 / m_tests:.4f}: {(mt_ps <= 0.05 / m_tests).sum()} significant")

# %%

if MAIN:
    from scipy import stats
    
    many = np.random.default_rng(11)
    all_ps = stats.ttest_ind(many.normal(size=(2000, m_tests, 20)), many.normal(size=(2000, m_tests, 20)), axis=-1).pvalue
    counts = {"uncorrected, p < 0.05": (all_ps < 0.05).sum(1), f"Bonferroni, p < 0.05 / {m_tests}": (all_ps < 0.05 / m_tests).sum(1)}
    for name, c in counts.items():
        print(f"{name:<28} mean discoveries {c.mean():.2f}; at least one in {(c >= 1).mean():.1%} of experiments")
    print(f"1 - 0.95^{m_tests} = {1 - 0.95**m_tests:.3f}")
    utils.plot_discoveries(counts, m_tests)

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # "forward" or "reverse"
        "Q2": "",  # "a" to "e"
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }
    my_reasons = {  # one sentence each: which result from this section are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Word
    
    quiz = Quiz(
        {
            "Q1": Word("forward", points=2, choices=("forward", "reverse")),
            "Q2": Interval("c", points=4),
            "Q3": Interval("d", points=4),
            "Q4": Interval("e", points=5),
            "Q5": Interval("c", points=5),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    P_quiz, Q_quiz = t.tensor([0.9, 0.1]), t.tensor([0.99, 0.01])
    print(f"forward KL(P || Q) = {kl_divergence(P_quiz, Q_quiz):.3f}   reverse KL(Q || P) = {kl_divergence(Q_quiz, P_quiz):.3f}")
    for name, (p_, q_) in {"sun": (0.9, 0.99), "rain": (0.1, 0.01)}.items():
        print(f"  {name}: forward term {p_ * math.log(p_ / q_):+.3f}   reverse term {q_ * math.log(q_ / p_):+.3f}")

# %%

if MAIN:
    for d in (50, 100, 150, 200):
        train_acc, test_acc = utils.shuffled_label_probe(n_train=200, d=d, seed=0)
        print(f"{d:>3} features, 200 examples of coin-flip labels: train accuracy {train_acc:.2f}, held-out accuracy {test_acc:.2f}")

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        """Which of five intervals a-e the value falls in, for four ascending edges."""
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {"Q2": [1.2, 1.5, 2.2, 5.0], "Q3": [40, 70, 85, 95], "Q4": [0.60, 0.80, 0.95, 0.99], "Q5": [0.70, 0.80, 0.90, 0.94]}
    
    # Q2: radius ratio of cluster A to cluster B, perplexity 30 (as in the lesson) and 100, over three data seeds
    q2_runs = {30: [], 100: []}
    for seed in range(3):
        X_q, y_q = utils.three_clusters(seed=seed)
        for perp in q2_runs:
            Z_q = TSNE(n_components=2, perplexity=perp, init="pca", random_state=seed).fit_transform(X_q)
            q2_runs[perp].append(utils.cluster_stats(Z_q, y_q)[0])
    X_q0, y_q0 = utils.three_clusters(seed=0)
    sigmas_100 = utils.sigmas_for_perplexity(t.tensor(X_q0), 100.0, conditional_neighbour_probs)
    print("median sigma per cluster at perplexity 100:", [round(sigmas_100[t.tensor(y_q0 == k)].median().item(), 2) for k in range(3)])
    # Q3: effective rank of 200 and of 100 samples of 512-d noise, over five seeds
    q3_runs = {n: [float(effective_rank(t.tensor(np.random.default_rng(seed).normal(size=(n, 512))))) for seed in range(5)] for n in (200, 100)}
    # Q4: training accuracy of the shuffled-label probe with 512 and with 200 features, over five seeds
    q4_runs = {d: [utils.shuffled_label_probe(200, d, seed)[0] for seed in range(5)] for d in (512, 200)}
    # Q5: coverage of the 95% bootstrap interval at n = 50 and n = 5, over three seeds of 1,000 simulations
    q5_runs = {n: [bootstrap_coverage(n, 1000, seed) for seed in range(3)] for n in (50, 5)}
    
    for name, runs, fmt in (("Q2: radius ratio A/B", q2_runs, "{:.2f}"), ("Q3: effective rank", q3_runs, "{:.1f}"), ("Q4: train accuracy", q4_runs, "{:.3f}"), ("Q5: coverage", q5_runs, "{:.3f}")):
        for setting, values in runs.items():
            print(f"{name}, setting {setting:>3}: " + ", ".join(fmt.format(v) for v in values) + f"   (mean {fmt.format(float(np.mean(values)))})")
    
    # one figure of all the quiz's runs: the setting you ran (grey) next to the quiz's setting (teal), one dot per seed
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    panels = [
        (axes[0], q2_runs, "Q2: t-SNE perplexity", "radius of A / radius of B", 1.0, "equal sizes"),
        (axes[1], q3_runs, "Q3: samples of 512-d noise", "effective rank", None, ""),
        (axes[2], q4_runs, "Q4: features (200 examples)", "train accuracy, shuffled labels", 0.5, "chance"),
        (axes[3], q5_runs, "Q5: sample size", "coverage of a 95% interval", 0.95, "the promise"),
    ]
    for ax, runs, xlabel, ylabel, reference, note in panels:
        for k, (setting, values) in enumerate(runs.items()):
            ax.scatter([k] * len(values), values, color="#64748B" if k == 0 else "#147D7E", s=22, zorder=3)
            ax.hlines(np.mean(values), k - 0.25, k + 0.25, color="#64748B" if k == 0 else "#147D7E")
        ax.set_xticks(range(len(runs)), [str(s) for s in runs])
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if reference is not None:
            ax.axhline(reference, color="grey", ls=":", lw=1)
            ax.text(len(runs) - 0.45, reference, note, ha="right", va="bottom", fontsize=7, color="grey")
    fig.suptitle("The quiz's runs: grey is the setting you ran, teal the one we changed it to (dots are seeds, bars are means)", fontsize=10)
    fig.tight_layout()
    plt.show()
    
    # the written key must still be what these runs produce
    assert quiz.questions["Q1"].key == ("forward" if kl_divergence(P_quiz, Q_quiz) > kl_divergence(Q_quiz, P_quiz) else "reverse"), "Q1 key has drifted"
    for question, runs in (("Q2", q2_runs[100]), ("Q3", q3_runs[100]), ("Q4", q4_runs[200]), ("Q5", q5_runs[5])):
        letters = {letter(value, EDGES[question]) for value in runs}
        assert letters == {quiz.questions[question].key}, f"{question} key has drifted: the seeds land in {sorted(letters)}"
    print("The written key matches these runs.")

# %%
