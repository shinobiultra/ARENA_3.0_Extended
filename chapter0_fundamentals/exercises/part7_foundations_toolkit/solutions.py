# %%


import math
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from jaxtyping import Float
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

# %%

if MAIN:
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
    p_model = t.tensor([0.85, 0.10, 0.03, 0.01, 0.01])
    guess_a = t.full((5,), 0.2)
    guess_b = t.tensor([0.98, 1e-8, 0.01, 0.005, 0.005])
    guess_b = guess_b / guess_b.sum()
    
    guess_kl = {}
    for name, guess in [("A", guess_a), ("B", guess_b)]:
        guess_kl[(name, "model first")] = kl_divergence(p_model, guess).item()
        guess_kl[(name, "guess first")] = kl_divergence(guess, p_model).item()
        print(f"guesser {name}: KL(model || guess) = {guess_kl[(name, 'model first')]:.2f}, KL(guess || model) = {guess_kl[(name, 'guess first')]:.2f}")
    utils.plot_kl_guess(TOKENS, p_model, guess_a, guess_b, guess_kl)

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

def effective_rank(X: Float[Tensor, "n d"]) -> Float[Tensor, ""]:
    """exp(entropy) of the normalised variances along the principal directions of X."""
    singular_values = t.linalg.svdvals(X - X.mean(0))
    p = singular_values**2 / (singular_values**2).sum()
    return t.exp(-t.special.xlogy(p, p).sum())


if MAIN:
    tests.test_effective_rank(effective_rank)

# %%

if MAIN:
    noise = t.tensor(np.random.default_rng(0).normal(size=(200, 512)))
    print(f"effective rank of 200 samples of 512-d noise: {effective_rank(noise):.1f}")

# %%

if MAIN:
    words, kinds = utils.word_list()  # kinds: 0 animal, 1 food, 2 job, 3 feeling
    alone = utils.word_vectors(gpt2, tokenizer, words)  # each word is a text of its own
    _, shares, coords = pca_svd(alone, 2)
    
    print(f"{len(words)} words with {alone.shape[1]} numbers each")
    print(f"component 1 keeps {shares[0]:.2%} of the variance, component 2 keeps {shares[1]:.3%}")
    print(f"effective rank {effective_rank(alone):.1f}")
    utils.plot_words(coords, shares, kinds)

# %%

if MAIN:
    small_group = (coords[:, 0] - coords[:, 0].median()).abs() > 1000  # the sign of a component is arbitrary, so use the distance
    print(f"the small group, all {small_group.sum()} words:")
    print("  " + ", ".join(word for word, small in zip(words, small_group) if small))
    print(f"the large group, every eighth of its {(~small_group).sum()} words:")
    print("  " + ", ".join([word for word, small in zip(words, small_group) if not small][::8]))

# %%

def matched_pairs(words: list[str], n_tokens: np.ndarray, vectors_of: Callable) -> Float[Tensor, "two_per_word d"]:
    """Every one-token word twice: the top half of the rows are the words alone, the bottom half the same words, in the
    same order, behind a newline."""
    one_token = [word for word, n in zip(words, n_tokens) if n == 1]
    return t.cat([vectors_of(one_token, ""), vectors_of(one_token, "\n")])


if MAIN:
    tests.test_matched_pairs(matched_pairs)

# %%

if MAIN:
    def vectors_of(words: list[str], front: str) -> Tensor:
        return utils.word_vectors(gpt2, tokenizer, words, front)
    
    
    pairs = matched_pairs(words, utils.count_tokens(tokenizer, words), vectors_of)
    half = len(pairs) // 2
    _, pair_shares, pair_coords = pca_svd(pairs, 1)
    if pair_coords[:half].mean() < pair_coords[half:].mean():
        pair_coords = -pair_coords  # the sign of a component is arbitrary: turn it so that the lone words are on the right
    right_side = pair_coords[:, 0] > pair_coords[:, 0].mean()
    print(f"{half} one-token words, each alone and behind a newline: component 1 keeps {pair_shares[0]:.2%} of the variance")
    print(f"  words on the right-hand side of component 1: {right_side[:half].sum()} of the {half} alone, {right_side[half:].sum()} of the {half} behind a newline")
    print(f"  mean length of the vectors: {pairs[:half].norm(dim=1).mean():.0f} alone, {pairs[half:].norm(dim=1).mean():.0f} behind a newline")
    
    behind = vectors_of(words, "\n")
    print(f"all {len(words)} words behind a newline: component 1 keeps {pca_svd(behind, 1)[1][0]:.1%}, effective rank {effective_rank(behind):.1f}")

# %%

if MAIN:
    print(f"{'':8}{'alone,':>16}{'alone,':>16}{'behind newline,':>18}{'behind newline,':>18}")
    print(f"{'word':8}{'place 0 (true)':>16}{'told place 1':>16}{'place 1 (true)':>18}{'told place 0':>18}")
    for word in ("cat", "dog", "happy"):
        lengths = [utils.vector_length(gpt2, tokenizer, word, front, places) for front, places in (("", [0]), ("", [1]), ("\n", [0, 1]), ("\n", [1, 0]))]
        print(f"{word:8}{lengths[0]:>16.0f}{lengths[1]:>16.0f}{lengths[2]:>18.0f}{lengths[3]:>18.0f}")
    
    one_token = [word for word, n in zip(words, utils.count_tokens(tokenizer, words)) if n == 1]
    print(f"all {len(one_token)} one-token words:")
    for name, front, places in (("alone, place 0 (true)", "", [0]), ("alone, told place 1", "", [1]), ("alone, told place 5", "", [5]), ("behind newline, told place 0", "\n", [1, 0])):
        lengths = [utils.vector_length(gpt2, tokenizer, word, front, places) for word in one_token]
        print(f"  {name:29} length {min(lengths):.0f} to {max(lengths):.0f}, mean {np.mean(lengths):.0f}")

# %%

def probe_by_directions(X: Float[Tensor, "n d"], labels: np.ndarray, ks: list[int], seed: int) -> dict[str, list[float]]:
    """Held-out accuracy of a probe that sees X along only k directions, for each k in ks: the top principal components,
    random directions (control) and the top components with shuffled labels (control)."""
    rng = np.random.default_rng(seed)
    train, test = utils.half_split(len(X), seed)
    centred = X - X[train].mean(0)
    top, _, _ = pca_svd(X[train], max(ks))
    random = t.tensor(rng.normal(size=top.shape), dtype=X.dtype)
    shuffled = rng.permutation(labels)

    def curve(directions: Tensor, y: np.ndarray) -> list[float]:
        return [utils.probe_accuracy(centred @ directions[:k].T, y, train, test) for k in ks]

    return {"top components": curve(top, labels), "random directions": curve(random, labels), "shuffled labels": curve(top, shuffled)}


if MAIN:
    tests.test_probe_by_directions(probe_by_directions)

# %%

if MAIN:
    ks = [1, 2, 3, 5, 10, 20, 50, 100]
    runs_alone = [probe_by_directions(alone, kinds, ks, seed) for seed in range(5)]
    runs_behind = [probe_by_directions(behind, kinds, ks, seed) for seed in range(5)]
    curves = {
        "alone": np.array([run["top components"] for run in runs_alone]),
        "behind a newline": np.array([run["top components"] for run in runs_behind]),
        "alone, random directions": np.array([run["random directions"] for run in runs_alone]),
        "alone, shuffled labels": np.array([run["shuffled labels"] for run in runs_alone]),
    }
    print(f"{'directions the probe may use':30}" + "".join(f"{k:>6}" for k in ks))
    for name, accuracy in curves.items():
        print(f"{name:30}" + "".join(f"{a:>6.0%}" for a in accuracy.mean(0)))
    
    _, shares_behind, coords_behind = pca_svd(behind, 2)
    utils.plot_word_story((coords, shares), (coords_behind, shares_behind), kinds, ks, curves)

# %%

if MAIN:
    def cosine(a: Tensor, b: Tensor) -> float:
        return float(a @ b / (a.norm() * b.norm()))
    
    
    row = {word: i for i, word in enumerate(words)}
    behind_centred = behind - behind.mean(0)
    print(f"{'cosine with cat':16}{'alone':>8}{'behind a newline':>19}{'... minus the mean':>21}")
    for other in ("dog", "happy", "doctor", "hedgehog"):
        print(f"{other:16}" + "".join(f"{cosine(X[row['cat']], X[row[other]]):>{width}.2f}" for X, width in ((alone, 8), (behind, 19), (behind_centred, 21))))
    gaussian = t.tensor(np.random.default_rng(0).normal(size=(2000, 768)))
    print(f"size of the cosine between two random directions in 768 dimensions: {np.mean([abs(cosine(a, b)) for a, b in zip(gaussian[:1000], gaussian[1000:])]):.3f} on average")

# %%

if MAIN:
    def shuffle_columns(X: Tensor) -> Tensor:
        """X with the values of each column in a random order, a different one for each column."""
        return t.stack([X[np.random.default_rng(i).permutation(len(X)), i] for i in range(X.shape[1])], dim=1)
    
    
    structured = t.tensor(utils.correlated_features())
    for name, X in (("toy with 5 hidden factors", structured), ("263 lone words", alone)):
        print(f"{name:26s} effective rank {effective_rank(X):5.1f}, after shuffling each column {effective_rank(shuffle_columns(X)):5.1f}")
    
    spectra = {name: t.linalg.svdvals(X - X.mean(0)).numpy() ** 2 for name, X in (("toy", structured), ("toy, each column shuffled", shuffle_columns(structured)))}
    utils.plot_scree(spectra, "Shuffling each column flattens the toy's spectrum")

# %%

if MAIN:
    variances = alone.var(0)
    largest = variances.argsort(descending=True)[:3]
    for column in largest.tolist():
        print(f"column {column}: {variances[column] / variances.sum():.2%} of the total variance")
    
    standardised = (alone - alone.mean(0)) / alone.std(0)  # now every column has variance 1
    print(f"every column scaled to variance 1: effective rank {effective_rank(standardised):.1f}, after shuffling {effective_rank(shuffle_columns(standardised)):.1f}")

# %%

if MAIN:
    for shift in (0.3, 2.0, 3.0, 5.0):
        kept, first, last = [], [], []
        for seed in range(5):
            X_toy, y_toy = utils.hidden_label_dataset(seed=seed, shift=shift)
            train, test = utils.half_split(len(X_toy), seed)
            X_toy = t.tensor(X_toy)
            components, toy_shares, _ = pca_svd(X_toy[train], 5)
            Z = (X_toy - X_toy[train].mean(0)) @ components.T
            kept.append(toy_shares[0])
            first.append(utils.probe_accuracy(Z[:, :1], y_toy, train, test))
            last.append(utils.probe_accuracy(Z[:, -1:], y_toy, train, test))
        print(f"shift {shift}: component 1 keeps {np.mean(kept):.0%}; a probe on component 1 gets {np.mean(first):.0%}, a probe on component 5 gets {np.mean(last):.0%}")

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
    def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
        """Linear CKA between two feature matrices, (n, d1) and (n, d2), for the same n examples."""
        X, Y = X - X.mean(0), Y - Y.mean(0)
        K, L = X @ X.T, Y @ Y.T  # dot products between examples
        return float(np.vdot(K, L) / (np.linalg.norm(K) * np.linalg.norm(L)))
    
    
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
    print(f"in the data:           radius A/B = {size_data:.2f}, gap(B, C) / gap(A, B) = {gap_data:.2f}")
    print(f"t-SNE (perplexity 30): radius A/B = {size_30:.2f}, gap(B, C) / gap(A, B) = {gap_30:.2f}")
    for seed in (1, 2, 3):
        X_new, y_new = utils.three_clusters(seed=seed)
        size, gap = utils.cluster_stats(TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(X_new), y_new)
        print(f"  t-SNE of three new clusters drawn the same way: radius A/B = {size:.2f}, gap(B, C) / gap(A, B) = {gap:.2f}")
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

def tsne_loss(P: Float[Tensor, "n n"], Y: Float[Tensor, "n 2"]) -> Float[Tensor, ""]:
    """KL(P || Q) over all pairs i != j, where Q comes from the Student-t curve 1 / (1 + squared distance) on the map."""
    pairs = ~t.eye(len(Y), dtype=t.bool)
    sq_dists = (Y[:, None] - Y[None]).pow(2).sum(-1)
    similarity = 1 / (1 + sq_dists[pairs])
    return kl_divergence(P[pairs], similarity / similarity.sum())


if MAIN:
    tests.test_tsne_loss(tsne_loss)

# %%

if MAIN:
    spreads = [0.3, 0.1, 0.03, 0.01]  # the standard deviation of cluster B; A keeps 1.0
    sizes = {"data": [], "own": [], "shared": []}
    maps = {}
    for spread in spreads:
        X_b, y_b = utils.three_clusters(spread_b=spread)
        X_b = t.tensor(X_b)
        own = utils.sigmas_for_perplexity(X_b, 30.0, conditional_neighbour_probs)
        shared = t.full_like(own, own.median())
        sizes["data"].append(utils.cluster_stats(X_b.numpy(), y_b)[0])
        for name, widths in (("own", own), ("shared", shared)):
            P_cond = conditional_neighbour_probs(X_b, widths)
            Z = utils.fit_map(utils.joint_probs(P_cond), X_b, tsne_loss)
            maps[(name, spread)] = Z
            sizes[name].append(utils.cluster_stats(Z, y_b)[0])
        neighbours = [utils.perplexity(P_cond)[t.tensor(y_b == k)].median().item() for k in range(3)]
        print(f"A is {sizes['data'][-1]:5.1f}x as wide as B; on the map {sizes['own'][-1]:.2f}x with own widths, {sizes['shared'][-1]:.2f}x with one width"
              f"   (neighbours per point with one width: A {neighbours[0]:.0f}, B {neighbours[1]:.0f}, C {neighbours[2]:.0f})")
    utils.plot_size_test(maps[("own", 0.1)], maps[("shared", 0.1)], y3, sizes["data"], sizes["own"], sizes["shared"])

# %%

if MAIN:
    noise_50d = np.random.default_rng(1).normal(size=(300, 50))
    noise_maps = {
        f"perplexity {perp:g}": TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(noise_50d)
        for perp in (2.0, 30.0, 100.0)
    }
    utils.plot_tsne_maps(noise_maps, "300 points of 50-dimensional Gaussian noise (there are no clusters)")

# %%

if MAIN:
    K = 10
    Z5 = TSNE(n_components=2, perplexity=5, init="pca", random_state=0).fit_transform(X3)
    Z15 = TSNE(n_components=2, perplexity=15, init="pca", random_state=0).fit_transform(X3)
    unrelated_map = Z30[np.random.default_rng(1).permutation(len(Z30))]  # same layout, points shuffled
    
    print(f"chance level k / (n - 1) = {K / (len(X3) - 1):.3f}")
    for name, Z in (("the data itself", X3), ("t-SNE, perplexity 5", Z5), ("t-SNE, perplexity 15", Z15), ("t-SNE, perplexity 30", Z30), ("shuffled map (control)", unrelated_map)):
        print(f"{name:24s} keeps {utils.knn_overlap(X3, Z, K):.2f} of each point's {K} nearest neighbours")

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
    w = t.linalg.solve(X_c.T @ X_c + lam * t.eye(X.shape[1], dtype=X.dtype, device=X.device), X_c.T @ (y - y_mean))
    return w, y_mean - x_mean @ w


if MAIN:
    tests.test_ridge_fit(ridge_fit)

# %%

if MAIN:
    words, kinds = utils.word_list()
    X_words = utils.word_vectors(gpt2, tokenizer, words, front="\n")
    X_words = (X_words - X_words.mean(0)) / X_words.std(0)  # one scale for all 768 numbers; no labels used
    y_words = t.tensor(np.where(kinds < 2, 1.0, -1.0))  # animal or food against job or feeling
    
    
    def probe_curve(ns: list[int], d: int, lam: float, shuffle: bool = False, repeats: int = 40, first_seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Accuracy on unseen words and length of the weight vector, both of shape (repeats, len(ns))."""
        accuracy, norms = np.zeros((repeats, len(ns))), np.zeros((repeats, len(ns)))
        for r in range(repeats):
            rng = np.random.default_rng(first_seed + r)
            order = t.tensor(rng.permutation(len(X_words)))
            columns = t.tensor(rng.choice(X_words.shape[1], size=d, replace=False))
            y = y_words[t.tensor(rng.permutation(len(y_words)))] if shuffle else y_words
            for j, n in enumerate(ns):
                train, test = order[:n], order[n:]
                w, b = ridge_fit(X_words[train][:, columns], y[train], lam)
                accuracy[r, j] = ((X_words[test][:, columns] @ w + b).sign() == y[test]).double().mean()
                norms[r, j] = w.norm()
        return accuracy, norms
    
    
    ns = [10, 20, 30, 40, 50, 60, 70, 80, 100, 120, 160, 200]
    free, free_norms = probe_curve(ns, d=60, lam=1e-6)
    penalised, _ = probe_curve(ns, d=60, lam=10.0)
    control, _ = probe_curve(ns, d=60, lam=1e-6, shuffle=True)
    
    print(f"{'training words':32}" + "".join(f"{n:>6}" for n in ns))
    for name, values in (("no penalty", free), ("penalty 10", penalised), ("shuffled labels, no penalty", control)):
        print(f"{name:32}" + "".join(f"{v:>6.2f}" for v in values.mean(0)))
    print(f"{'median length of the weights':32}" + "".join(f"{v:>6.2f}" for v in np.median(free_norms, axis=0)))
    print(f"standard error of the accuracies: at most {max(a.std(0, ddof=1).max() for a in (free, penalised, control)) / np.sqrt(len(free)):.3f}")
    utils.plot_probe_vs_examples(ns, {"no penalty": free, "penalty 10": penalised, "shuffled labels, no penalty": control}, np.median(free_norms, axis=0), d=60)

# %%

if MAIN:
    studies, first_test, truth = utils.probe_studies(n_studies=400, n_splits=40)  # don't print `truth` yet
    mine = studies[0]  # one study: the test accuracy of 40 splits of the same 160 examples
    print("test accuracy of my first five splits:", ", ".join(f"{a:.2f}" for a in mine[:5]))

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

def coverage(samples: Float[np.ndarray, "n_studies n"], truth: float, rng: np.random.Generator) -> tuple[Float[np.ndarray, "n_studies 2"], float]:
    """The 95% bootstrap interval for the mean of each row, and the share of the intervals that contain `truth`."""
    intervals = np.array([bootstrap_ci(row, lambda a: a.mean(-1), 1000, 0.05, rng) for row in samples])
    return intervals, float(np.mean((intervals[:, 0] <= truth) & (truth <= intervals[:, 1])))


if MAIN:
    tests.test_coverage(coverage)

# %%

if MAIN:
    for n in (50, 5):
        normal_studies = np.random.default_rng(0).normal(size=(1000, n))
        _, share = coverage(normal_studies, 0.0, np.random.default_rng(1))
        print(f"{n:>2} values in each study: {share:.1%} of 1,000 intervals contain the true mean")

# %%

if MAIN:
    low, high = bootstrap_ci(mine, lambda a: a.mean(-1), n_boot=5000, alpha=0.05, rng=np.random.default_rng(0))
    print(f"mean accuracy over my 40 splits: {mine.mean():.3f}, 95% bootstrap interval ({low:.3f}, {high:.3f})")
    print(f"single splits range from {mine.min():.2f} to {mine.max():.2f}")

# %%

if MAIN:
    rows = {
        "5 splits": studies[:, :5],
        "40 splits": studies,
        "100 test examples of one split": first_test,  # 1.0 where the first split's probe was right, 0.0 where it was wrong
    }
    results = {name: coverage(values, truth, np.random.default_rng(2)) for name, values in rows.items()}
    print(f"true accuracy: {truth:.3f}")
    for name, (intervals, share) in results.items():
        print(f"resampling {name:32s} the interval contains the truth in {share:.0%} of 400 studies; mean width {np.diff(intervals).mean():.3f}")
    utils.plot_hit_rates({name: r[0] for name, r in results.items()}, truth, {name: r[1] for name, r in results.items()})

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
        "Q6": "",
    }
    my_reasons = {  # one sentence each: which result from this section are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
        "Q6": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Word
    
    quiz = Quiz(
        {
            "Q1": Word("forward", points=2, choices=("forward", "reverse")),
            "Q2": Interval("b", points=3),
            "Q3": Interval("c", points=3),
            "Q4": Interval("d", points=4),
            "Q5": Interval("e", points=4),
            "Q6": Interval("a", points=4),
        }
    )
    quiz.score(my_answers)

# %%

if MAIN:
    def letter(value: float, edges: list[float]) -> str:
        """Which of five intervals a-e the value falls in, for four ascending edges."""
        return "abcde"[sum(value >= edge for edge in edges)]
    
    
    EDGES = {"Q2": [1.5, 5, 20, 60], "Q3": [1.1, 1.4, 2.0, 4.0], "Q4": [40, 70, 85, 95], "Q5": [0.50, 0.56, 0.66, 0.72], "Q6": [0.15, 0.28, 0.40, 0.60]}
    
    # Q1: both directions of the KL for the forecaster who is almost sure
    P_quiz, Q_quiz = t.tensor([0.9, 0.1]), t.tensor([0.99, 0.01])
    forward, reverse = kl_divergence(P_quiz, Q_quiz).item(), kl_divergence(Q_quiz, P_quiz).item()
    print(f"Q1: forward KL {forward:.3f}, reverse KL {reverse:.3f}")
    # Q2: one word alone, all others behind a newline. First cat, then every other one-token word in turn
    behind = utils.word_vectors(gpt2, tokenizer, words, front="\n")
    alone = utils.word_vectors(gpt2, tokenizer, words)
    q2_one = []
    for i in np.flatnonzero(utils.count_tokens(tokenizer, words) == 1):
        table = behind.clone()
        table[i] = alone[i]
        q2_one.append(effective_rank(table).item())
    q2_runs = {"none": [effective_rank(behind).item()], "one": q2_one}
    print(f"Q2: effective rank with cat alone {q2_one[0]:.2f}; over all {len(q2_one)} one-token words {min(q2_one):.2f} to {max(q2_one):.2f}")
    # Q3: radius ratio of cluster A to cluster B over three data seeds
    q3_runs = {30: [], 100: []}
    for seed in range(3):
        X_q, y_q = utils.three_clusters(seed=seed)
        for perp in q3_runs:
            Z_q = TSNE(n_components=2, perplexity=perp, init="pca", random_state=0).fit_transform(X_q)
            q3_runs[perp].append(utils.cluster_stats(Z_q, y_q)[0])
    X_q0, y_q0 = utils.three_clusters(seed=0)
    sigmas_100 = utils.sigmas_for_perplexity(t.tensor(X_q0), 100.0, conditional_neighbour_probs)
    print("Q3: median width in clusters A, B, C at perplexity 100:", [round(sigmas_100[t.tensor(y_q0 == k)].median().item(), 2) for k in range(3)])
    # Q4: effective rank of noise over five seeds
    q4_runs = {n: [effective_rank(t.tensor(np.random.default_rng(seed).normal(size=(n, 512)))).item() for seed in range(5)] for n in (200, 100)}
    # Q5: probe on 60 or 20 numbers, 60 training words, three sets of 40 repeats
    q5_runs = {d: [probe_curve([60], d=d, lam=1e-6, first_seed=1000 * s)[0].mean() for s in range(3)] for d in (60, 20)}
    # Q6: share of studies whose interval contains the truth, three sets of 400 studies
    q6_runs = {40: [], 400: []}
    for seed in range(3):
        studies_q, _, truth_q = utils.probe_studies(n_studies=400, n_splits=400, seed=seed)
        for n_splits in q6_runs:
            q6_runs[n_splits].append(coverage(studies_q[:, :n_splits], truth_q, np.random.default_rng(2))[1])
    
    for name, runs, fmt in (("Q3: radius ratio A/B", q3_runs, "{:.2f}"), ("Q4: effective rank", q4_runs, "{:.1f}"), ("Q5: accuracy", q5_runs, "{:.3f}"), ("Q6: share of intervals", q6_runs, "{:.3f}")):
        for setting, values in runs.items():
            print(f"{name}, setting {setting:>3}: " + ", ".join(fmt.format(v) for v in values) + f"   (mean {fmt.format(float(np.mean(values)))})")
    
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
    panels = [
        (q2_runs, "Q2: words without a newline", "effective rank"),
        (q3_runs, "Q3: t-SNE perplexity", "radius of A / radius of B"),
        (q4_runs, "Q4: samples of 512-d noise", "effective rank"),
        (q5_runs, "Q5: numbers the probe sees", "accuracy on new words"),
        (q6_runs, "Q6: splits in each study", "intervals with the truth"),
    ]
    for ax, (runs, xlabel, ylabel) in zip(axes, panels):
        for k, (setting, values) in enumerate(runs.items()):
            colour = "#64748B" if k == 0 else "#147D7E"
            ax.scatter([k] * len(values), values, color=colour, s=22, zorder=3)
            ax.hlines(np.mean(values), k - 0.25, k + 0.25, color=colour)
        ax.set_xticks(range(len(runs)), [str(s) for s in runs])
        ax.set_xlim(-0.6, len(runs) - 0.4)
        ax.set_ylim(0, None)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    fig.suptitle("Grey: the setting from the lesson. Teal: the quiz's setting. One dot for each seed (Q2: for each word), a bar at the mean", fontsize=10)
    fig.tight_layout()
    plt.show()
    
    # the written key must still be what these runs produce
    assert quiz.questions["Q1"].key == ("forward" if forward > reverse else "reverse"), "Q1 key has drifted"
    for question, values in (("Q2", q2_runs["one"]), ("Q3", q3_runs[100]), ("Q4", q4_runs[100]), ("Q5", q5_runs[20]), ("Q6", q6_runs[400])):
        letters = {letter(value, EDGES[question]) for value in values}
        assert letters == {quiz.questions[question].key}, f"{question} key has drifted: the runs land in {sorted(letters)}"
    print("The written key matches these runs.")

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
