"""Plotting and data helpers for [0.7] Foundations Toolkit.

Nothing in here is part of the method you're learning: it's plotting code, toy-data generators, the
GPT-2 download and the few helpers the notebook provides for you (`sigmas_for_perplexity`, `umap_sigmas`,
`knn_overlap`). Every method you implement lives in the notebook.
"""

from __future__ import annotations

import gzip
import math
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F

COLOURS = np.array(["#147D7E", "#C73E3A", "#E0A030"])
CLUSTER_NAMES = ["A (spread 1.0)", "B (spread 0.1)", "C (spread 1.0, far away)"]

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


# ----------------------------------------------------------------------------------------------
# Part 1: entropy, cross-entropy and KL
# ----------------------------------------------------------------------------------------------


def load_gpt2(device: t.device):
    """GPT-2 Small and its tokenizer from the Hugging Face Hub, pinned to one revision (about 0.5 GB)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)
    model = AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_REVISION).to(device).eval()
    model.requires_grad_(False)
    return model, tokenizer


@t.no_grad()
def gpt2_bits_per_byte(model, tokenizer, text: str) -> float:
    """Bits GPT-2 Small needs per byte of `text`: the sum of -log2 p(token | earlier tokens), divided by the number
    of UTF-8 bytes. The first token is predicted from the end-of-text token. `text` must fit in 1,024 tokens."""
    ids = [tokenizer.eos_token_id] + tokenizer(text)["input_ids"]
    assert len(ids) <= 1024, f"text is {len(ids)} tokens; GPT-2's context is 1,024"
    tokens = t.tensor([ids], device=model.device)
    logprobs = model(tokens).logits.float().log_softmax(-1)
    nats = -logprobs[0, :-1].gather(-1, tokens[0, 1:, None]).sum().item()
    return nats / math.log(2) / len(text.encode("utf-8"))


def gzip_bits_per_byte(text: str) -> float:
    """Bits per byte gzip (level 9) needs for `text`, header included."""
    raw = text.encode("utf-8")
    return 8 * len(gzip.compress(raw, compresslevel=9, mtime=0)) / len(raw)


def random_hex(n_chars: int, seed: int = 0) -> str:
    """Random hexadecimal text: 4 bits per character is the best any code can do."""
    rng = np.random.default_rng(seed)
    return "".join(rng.choice(list("0123456789abcdef"), size=n_chars))


# Copies of Part 1's inputs, so that the section's figure at the end of Part 3 can be drawn by a learner who skipped Part 1.

PARAGRAPH = (
    "The keeper of the lighthouse climbed the hundred and twelve steps every evening, carrying a can of oil in one hand and a "
    "lantern in the other. By the time he reached the top, the sun had usually slipped behind the headland, and the sea below "
    "had turned the colour of slate. He trimmed the wick, wiped the great lens with a soft cloth, and lit the flame, which "
    "the glass bent into a single white beam that swept across the water once every ten seconds. Ships passing in the night "
    "relied on that beam to tell them where the rocks were, though few of the sailors ever learned the keeper's name. On clear "
    "nights he sat by the window with a cup of tea and a book, glancing up whenever the light came round, and on foggy nights "
    "he rang the bell by the door until the mist began to lift."
)


def lens_toy() -> tuple[list[str], t.Tensor, t.Tensor, t.Tensor]:
    """Part 1's toy logit lens: the five tokens, the final layer's distribution and lenses A and B."""
    TOKENS = [" Paris", " France", " the", " Europe", " a"]
    p_final = t.tensor([0.85, 0.10, 0.03, 0.01, 0.01])
    lens_a = t.full((5,), 0.2)
    lens_b = t.tensor([0.98, 1e-8, 0.01, 0.005, 0.005])
    lens_b = lens_b / lens_b.sum()
    return TOKENS, p_final, lens_a, lens_b


def lens_kl_reference() -> dict[tuple[str, str], float]:
    """Part 1's lens KLs in both directions, computed with `F.kl_div` instead of your `kl_divergence`."""
    _, p_final, lens_a, lens_b = lens_toy()

    def kl(p: t.Tensor, q: t.Tensor) -> float:
        return F.kl_div(q.log(), p, reduction="sum").item()  # KL(p || q) in nats

    return {(name, direction): kl(p_final, lens) if direction == "fwd" else kl(lens, p_final)
            for name, lens in [("A", lens_a), ("B", lens_b)] for direction in ("fwd", "rev")}


def part1_results(device: t.device) -> tuple[dict[tuple[str, str], float], dict[str, tuple[float, float]]]:
    """Part 1's two results for the section's figure, `lens_kl` and `compression`, recomputed for a learner who skipped
    Part 1. Loads GPT-2 Small (about 0.5 GB the first time)."""
    gpt2, tokenizer = load_gpt2(device)
    texts = {"English paragraph": PARAGRAPH, "random hex (control)": random_hex(len(PARAGRAPH))}
    compression = {name: (gpt2_bits_per_byte(gpt2, tokenizer, text), gzip_bits_per_byte(text)) for name, text in texts.items()}
    return lens_kl_reference(), compression


def plot_kl_weather(p: t.Tensor, q: t.Tensor, fwd_terms: t.Tensor, rev_terms: t.Tensor) -> None:
    """Left: the true weather and the forecast. Right: each outcome's term of the two KL directions."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(2)
    axes[0].bar(x - 0.2, p, 0.4, label="P: how often it happens", color="#147D7E")
    axes[0].bar(x + 0.2, q, 0.4, label="Q: the forecast", color="#E0A030")
    axes[0].set_xticks(x, ["sun", "rain"])
    axes[0].set_ylabel("probability")
    axes[0].set_title("A town that is sunny 90% of the time,\na forecaster who always says 50/50")
    axes[0].legend(frameon=False)
    axes[1].bar(x - 0.2, fwd_terms, 0.4, label=f"KL(P||Q) terms, sum = {fwd_terms.sum():.3f}", color="#147D7E")
    axes[1].bar(x + 0.2, rev_terms, 0.4, label=f"KL(Q||P) terms, sum = {rev_terms.sum():.3f}", color="#C73E3A")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(x, ["sun", "rain"])
    axes[1].set_ylabel("extra surprise per outcome (nats)")
    axes[1].set_title("Per-outcome terms can be negative;\nthe sum never is")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_kl_lens(
    tokens: list[str], p_final: t.Tensor, lens_a: t.Tensor, lens_b: t.Tensor, kl: dict[tuple[str, str], float]
) -> None:
    """Left: the three distributions over a five-token vocabulary. Right: both KL directions for both lenses.
    `kl` maps (lens, "fwd" | "rev") to a number of nats."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(tokens))
    axes[0].bar(x - 0.27, p_final, 0.27, label="final layer", color="#64748B")
    axes[0].bar(x, lens_a, 0.27, label="lens A (knows nothing)", color="#E0A030")
    axes[0].bar(x + 0.27, lens_b, 0.27, label="lens B (confident)", color="#7C4DBA")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-9, 2)
    axes[0].set_xticks(x, tokens)
    axes[0].set_ylabel("probability (log scale)")
    axes[0].set_title('"The Eiffel Tower is in" (toy 5-token vocabulary)')
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    xx = np.arange(2)
    axes[1].bar(xx - 0.2, [kl[("A", "fwd")], kl[("B", "fwd")]], 0.4, label="KL(final || lens)", color="#147D7E")
    axes[1].bar(xx + 0.2, [kl[("A", "rev")], kl[("B", "rev")]], 0.4, label="KL(lens || final)", color="#C73E3A")
    axes[1].set_xticks(xx, ["lens A", "lens B"])
    axes[1].set_ylabel("nats")
    axes[1].set_title("The ranking flips with the direction")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].set_ylim(0, 1.9)
    fig.tight_layout()
    plt.show()


def plot_compression(results: dict[str, tuple[float, float]]) -> None:
    """Bits per byte of GPT-2 and of gzip on each named text. `results[name] = (gpt2, gzip)`."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    names = list(results)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [results[n][0] for n in names], 0.4, label="GPT-2 Small", color="#147D7E")
    ax.bar(x + 0.2, [results[n][1] for n in names], 0.4, label="gzip", color="#E0A030")
    ax.axhline(8, color="#64748B", lw=0.8, ls=":")
    ax.text(len(names) - 0.55, 8.1, "8 bits: no compression", ha="right", fontsize=8, color="#64748B")
    ax.set_xticks(x, names)
    ax.set_ylabel("bits per byte (lower is better)")
    ax.set_ylim(0, 9.5)
    ax.set_title("A language model is a compressor, until the text is random")
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------------------
# Part 2: covariance, PCA, effective rank
# ----------------------------------------------------------------------------------------------


def hidden_label_dataset(n: int = 400, d: int = 5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A dataset where the label lives in a direction with almost no variance.

    One direction is loud (standard deviation 4) but has nothing to do with the label. Three are quiet noise
    (standard deviation 0.5). One is very quiet (standard deviation 0.1) and shifts by -0.3 or +0.3 with the label.
    The five directions are rotated by a random orthogonal matrix, so no single coordinate gives anything away."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    stds = np.array([4.0] + [0.5] * (d - 2) + [0.1])
    Z = rng.normal(size=(n, d)) * stds
    Z[:, -1] += 0.3 * (2 * y - 1)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return Z @ Q.T, y


def correlated_features(n: int = 1000, d: int = 64, latent: int = 5, seed: int = 0) -> np.ndarray:
    """Features that move together: `latent` hidden factors, mixed into `d` features, plus a little noise."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, latent)) @ rng.normal(size=(latent, d)) + 0.3 * rng.normal(size=(n, d))


def plot_pca_trap(X: np.ndarray, y: np.ndarray, projections: np.ndarray, ratios: np.ndarray) -> None:
    """Class histograms along the first and the last principal component of the hidden-label dataset."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, col, name in ((axes[0], 0, "first"), (axes[1], -1, "last")):
        for k, colour in enumerate(("#147D7E", "#C73E3A")):
            ax.hist(projections[y == k, col], bins=30, alpha=0.65, color=colour, label=f"class {k}")
        ax.set_xlabel(f"projection on the {name} principal component")
        ax.set_ylabel("count")
        ax.set_title(f"The {name} component keeps {100 * ratios[col]:.1f}% of the variance")
        ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()


def plot_scree(spectra: dict[str, np.ndarray], title: str) -> None:
    """Sorted eigenvalue shares (log scale) of several datasets on the same axes."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for name, ev in spectra.items():
        share = ev / ev.sum()
        ax.plot(np.arange(1, len(share) + 1), share, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("component")
    ax.set_ylabel("share of the variance (log scale)")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------------------
# Part 3: t-SNE and UMAP
# ----------------------------------------------------------------------------------------------


def perplexity(P_cond: t.Tensor) -> t.Tensor:
    """Effective number of neighbours of each point: exp(entropy of its row), entropy in nats."""
    return t.exp(-t.special.xlogy(P_cond, P_cond).sum(-1))


def sigmas_for_perplexity(
    X: t.Tensor,
    target: float,
    probs_fn: Callable[[t.Tensor, t.Tensor], t.Tensor],
    iters: int = 64,
) -> t.Tensor:
    """Binary search (in log space) for each point's sigma so that its row of `probs_fn(X, sigmas)` has the target
    perplexity. Pass the `conditional_neighbour_probs` you wrote."""
    lo = t.full((X.shape[0],), -20.0, dtype=X.dtype)
    hi = t.full((X.shape[0],), 20.0, dtype=X.dtype)
    for _ in range(iters):
        mid = (lo + hi) / 2
        too_many = perplexity(probs_fn(X, mid.exp())) > target
        hi = t.where(too_many, mid, hi)
        lo = t.where(too_many, lo, mid)
    return ((lo + hi) / 2).exp()


def three_clusters(seed: int = 0, spread_b: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """300 points in 2D: A (spread 1.0), B (spread `spread_b`, 8 to the right of A), C (spread 1.0, 32 to the right of B)."""
    rng = np.random.default_rng(seed)
    centres = [(0.0, 0.0), (8.0, 0.0), (40.0, 0.0)]
    spreads = [1.0, spread_b, 1.0]
    X = np.concatenate([rng.normal(c, s, size=(100, 2)) for c, s in zip(centres, spreads)])
    return X, np.repeat(np.arange(3), 100)


def cluster_stats(Z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(radius of A / radius of B, gap from B to C / gap from A to B) for a 2D layout of the three clusters."""

    def radius(P: np.ndarray) -> float:
        return float(np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean()))

    cents = [Z[y == k].mean(0) for k in range(3)]
    size_ratio = radius(Z[y == 0]) / radius(Z[y == 1])
    gap_ratio = np.linalg.norm(cents[2] - cents[1]) / np.linalg.norm(cents[1] - cents[0])
    return size_ratio, float(gap_ratio)


def plot_three_clusters(X: np.ndarray, Z: np.ndarray, y: np.ndarray, perp: float) -> None:
    """The three clusters in the data (left) and in a t-SNE map (right)."""
    s0, g0 = cluster_stats(X, y)
    s1, g1 = cluster_stats(Z, y)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k in range(3):
        axes[0].scatter(*X[y == k].T, s=6, c=COLOURS[k], label=CLUSTER_NAMES[k])
        axes[1].scatter(*Z[y == k].T, s=6, c=COLOURS[k])
    axes[0].set_title(f"Original data: A is {s0:.0f}x wider than B;\nC is {g0:.0f}x further from B than A is")
    axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    axes[1].set_title(f"t-SNE (perplexity {perp:g}): A is {s1:.1f}x wider than B;\ngap ratio {g1:.1f}")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    plt.show()


def plot_tsne_maps(maps: dict[str, np.ndarray], title: str) -> None:
    """One scatter per named 2D layout, side by side."""
    fig, axes = plt.subplots(1, len(maps), figsize=(4 * len(maps), 4))
    for ax, (name, Z) in zip(np.atleast_1d(axes), maps.items()):
        ax.scatter(*Z.T, s=6, c="#64748B")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def umap_sigmas(knn_dists: t.Tensor, rhos: t.Tensor, target: float, iters: int = 64) -> t.Tensor:
    """For each point, the sigma at which its k neighbours' memberships exp(-(d - rho) / sigma) add up to `target`
    (UMAP uses log2 of k). `knn_dists` has shape (n, k), `rhos` shape (n,) is each point's nearest-neighbour distance."""
    excess = (knn_dists - rhos[:, None]).clamp(min=0)
    lo = t.full_like(rhos, -20.0)
    hi = t.full_like(rhos, 20.0)
    for _ in range(iters):
        mid = (lo + hi) / 2
        total = t.exp(-excess / mid.exp()[:, None]).sum(-1)
        hi = t.where(total > target, mid, hi)
        lo = t.where(total > target, lo, mid)
    return ((lo + hi) / 2).exp()


def knn_overlap(A: np.ndarray, B: np.ndarray, k: int) -> float:
    """Mean fraction of a point's k nearest neighbours in layout A that are also among its k nearest in layout B."""
    from sklearn.neighbors import NearestNeighbors

    def neighbours(P: np.ndarray) -> np.ndarray:
        return NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P, return_distance=False)[:, 1:]

    na, nb = neighbours(A), neighbours(B)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(na, nb)]))


def plot_signature(
    lens_kl: dict[tuple[str, str], float],
    compression: dict[str, tuple[float, float]],
    size_ratios: dict[str, tuple[float, float]],
) -> None:
    """The section's one figure, three panels, each with a control that should fail: the two lenses in both KL
    directions, GPT-2 against gzip on English and on random text, and the size ratio of cluster A to cluster B in the
    data and in a t-SNE map, for clusters of different spread and for a control where the spreads are equal.
    `size_ratios` maps a label to (ratio in the data, ratio in the map)."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1, 1]})
    xx = np.arange(2)
    axes[0].bar(xx - 0.2, [lens_kl[("A", "fwd")], lens_kl[("B", "fwd")]], 0.4, label="KL(final || lens)", color="#147D7E")
    axes[0].bar(xx + 0.2, [lens_kl[("A", "rev")], lens_kl[("B", "rev")]], 0.4, label="KL(lens || final)", color="#C73E3A")
    axes[0].set_xticks(xx, ["lens A (knows nothing)", "lens B (confident)"], fontsize=8)
    axes[0].set_ylabel("nats")
    axes[0].set_title("Which lens wins depends on\nthe order of the arguments")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylim(0, 1.9)
    names = list(compression)
    x = np.arange(len(names))
    axes[1].bar(x - 0.2, [compression[n][0] for n in names], 0.4, label="GPT-2 Small", color="#147D7E")
    axes[1].bar(x + 0.2, [compression[n][1] for n in names], 0.4, label="gzip", color="#E0A030")
    axes[1].set_xticks(x, names)
    axes[1].set_ylabel("bits per byte")
    axes[1].set_title("GPT-2 beats gzip on English and\nloses its edge on random text")
    axes[1].set_ylim(0, 5.6)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    labels = list(size_ratios)
    x = np.arange(len(labels))
    axes[2].bar(x - 0.2, [size_ratios[k][0] for k in labels], 0.4, label="in the data", color="#64748B")
    axes[2].bar(x + 0.2, [size_ratios[k][1] for k in labels], 0.4, label="in the t-SNE map", color="#147D7E")
    axes[2].axhline(1, color="black", lw=0.8, ls=":")
    axes[2].set_xticks(x, labels, fontsize=8)
    axes[2].set_ylabel("radius of cluster A / radius of cluster B")
    axes[2].set_title("t-SNE draws the clusters the same size,\nwhatever their true sizes")
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------------------
# Part 4: least squares, ridge and logistic probes
# ----------------------------------------------------------------------------------------------


def shuffled_label_probe(n_train: int, d: int, seed: int, n_test: int = 200) -> tuple[float, float]:
    """(train accuracy, test accuracy) of scikit-learn's logistic regression on `n_train` examples with `d` Gaussian
    features and labels that are a fair coin flip: there is nothing to learn, so test accuracy must sit at 0.5."""
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_train + n_test, d))
    y = rng.integers(0, 2, size=n_train + n_test)
    probe = LogisticRegression(max_iter=5000).fit(X[:n_train], y[:n_train])
    return probe.score(X[:n_train], y[:n_train]), probe.score(X[n_train:], y[n_train:])


def probe_split(
    n_train: int, d: int, shuffle: bool, seed: int = 0, n_test: int = 2000
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train and test sets of Gaussian features with balanced labels in {-1, +1}. The real label is the sign of
    (the sum of the first 10 features + noise), so 10 features carry it and the rest are distractors. With
    `shuffle=True` the labels are permuted, which keeps them balanced and destroys any link to the features."""

    def draw(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        X = rng.normal(size=(n, d))
        score = X[:, :10].sum(1) + rng.normal(size=n)
        y = np.where(score > np.median(score), 1.0, -1.0)
        return X, (rng.permutation(y) if shuffle else y)

    X_train, y_train = draw(n_train, np.random.default_rng(seed))
    X_test, y_test = draw(n_test, np.random.default_rng(seed + 1))
    return X_train, y_train, X_test, y_test


def plot_probe_vs_examples(ns: list[int], results: dict[str, list[float]], d: int) -> None:
    """Train and test accuracy of a ridge probe against the number of training examples, for real and shuffled labels."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    styles = {
        "real labels, train": ("#147D7E", "-", "o"),
        "real labels, test": ("#147D7E", "--", "s"),
        "shuffled labels, train": ("#C73E3A", "-", "o"),
        "shuffled labels, test (the control)": ("#C73E3A", "--", "s"),
    }
    for name, (colour, line, marker) in styles.items():
        ax.plot(ns, results[name], color=colour, ls=line, marker=marker, ms=4, label=name)
    ax.axhline(0.5, color="grey", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel(f"training examples ({d} features)")
    ax.set_ylabel("accuracy")
    ax.set_title("More examples than features is what stops the probe memorising")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------------------
# Part 5: bootstrap, Monte Carlo standard errors, permutation nulls
# ----------------------------------------------------------------------------------------------


def probe_task(strength: float = 1.5, d: int = 20, n: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """One small probing dataset: `n` examples of `d` Gaussian features whose binary label leans on one direction."""
    rng = np.random.default_rng(0)
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    X = rng.normal(size=(n, d))
    return X, (X @ direction * strength + rng.normal(size=n) > 0).astype(int)


def probe_accuracy_for_split(X: np.ndarray, y: np.ndarray, seed: int, n_train: int = 60) -> float:
    """Held-out accuracy of a logistic-regression probe trained on `n_train` examples chosen by `seed`; the rest are the test set."""
    from sklearn.linear_model import LogisticRegression

    order = np.random.default_rng(seed).permutation(len(X))
    train, test = order[:n_train], order[n_train:]
    return float(LogisticRegression().fit(X[train], y[train]).score(X[test], y[test]))


def plot_bootstrap_means(sample: np.ndarray, boot_means: np.ndarray, interval: tuple[float, float]) -> None:
    """The bootstrap distribution of a sample mean, with the sample's own mean and the percentile interval."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(boot_means, bins=40, color="#147D7E", alpha=0.8)
    ax.axvline(sample.mean(), color="black", lw=1.2, label=f"sample mean {sample.mean():.3f}")
    ax.axvspan(*interval, color="#E0A030", alpha=0.3, label=f"95% interval ({interval[0]:.3f}, {interval[1]:.3f})")
    ax.set_xlabel("mean of a resample")
    ax.set_ylabel("count")
    ax.set_title(f"{len(boot_means):,} resamples of one sample of {len(sample)}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_p_values(null_ps: np.ndarray, effect_ps: np.ndarray) -> None:
    """Histograms of permutation p-values: flat when there is no effect, piled up near zero when there is one."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, ps, colour, title in (
        (axes[0], null_ps, "#64748B", f"No effect (the control): {(null_ps <= 0.05).mean():.1%} below 0.05"),
        (axes[1], effect_ps, "#147D7E", f"A planted effect: {(effect_ps <= 0.05).mean():.1%} below 0.05"),
    ):
        ax.hist(ps, bins=bins, color=colour)
        ax.set_xlabel("permutation p-value")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("experiments")
    fig.tight_layout()
    plt.show()


def plot_discoveries(counts: dict[str, np.ndarray], m: int) -> None:
    """How many of `m` null results come out significant, over many repeated experiments, for each way of deciding."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ks = np.arange(0, 8)
    for offset, colour, (name, c) in zip((-0.2, 0.2), ("#C73E3A", "#147D7E"), counts.items()):
        ax.bar(ks + offset, [(c == k).mean() for k in ks], 0.4, color=colour, label=f"{name}: at least one in {(c >= 1).mean():.0%} of experiments")
    ax.set_xlabel(f"number of 'significant' results among {m} null metrics")
    ax.set_ylabel("share of experiments")
    ax.set_title(f"{m} tests of nothing: how many discoveries?")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plt.show()
