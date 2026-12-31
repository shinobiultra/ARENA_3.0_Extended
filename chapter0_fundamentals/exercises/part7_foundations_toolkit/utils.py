"""Plotting and data helpers for [0.7] Foundations Toolkit.

Nothing in here is part of the method you're learning: it's plotting code, toy-data generators, GPT-2 and its word
vectors, and the few helpers the notebook provides for you (`probe_accuracy`, `sigmas_for_perplexity`, `umap_sigmas`,
`knn_overlap`). Every method you implement lives in the notebook.
"""

from __future__ import annotations

import gzip
import math
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t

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


def plot_kl_guess(
    tokens: list[str], p_model: t.Tensor, guess_a: t.Tensor, guess_b: t.Tensor, kl: dict[tuple[str, str], float]
) -> None:
    """Left: the model and two guessers over a five-token vocabulary. Right: both KL directions for both guessers.
    `kl` maps (guesser, "model first" | "guess first") to a number of nats."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(tokens))
    axes[0].bar(x - 0.27, p_model, 0.27, label="the model", color="#64748B")
    axes[0].bar(x, guess_a, 0.27, label="guesser A (20% each)", color="#E0A030")
    axes[0].bar(x + 0.27, guess_b, 0.27, label="guesser B (nearly sure of Paris)", color="#7C4DBA")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-9, 40)
    axes[0].set_xticks(x, tokens)
    axes[0].set_ylabel("probability (log scale)")
    axes[0].set_title('"The Eiffel Tower is in" (toy 5-token vocabulary)')
    axes[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
    xx = np.arange(2)
    axes[1].bar(xx - 0.2, [kl[(g, "model first")] for g in "AB"], 0.4, label="KL(model || guess)", color="#147D7E")
    axes[1].bar(xx + 0.2, [kl[(g, "guess first")] for g in "AB"], 0.4, label="KL(guess || model)", color="#C73E3A")
    axes[1].set_xticks(xx, ["guesser A", "guesser B"])
    axes[1].set_ylabel("nats (lower is closer)")
    axes[1].set_title("The ranking flips with the direction")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].set_ylim(0, 1.95)
    fig.tight_layout()
    plt.show()


def plot_compression(results: dict[str, tuple[float, float]]) -> None:
    """Bits per byte of GPT-2 and of gzip on each named text. `results[name] = (gpt2, gzip)`."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    names = list(results)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [results[n][0] for n in names], 0.4, label="GPT-2 Small, ideal code length", color="#147D7E")
    ax.bar(x + 0.2, [results[n][1] for n in names], 0.4, label="gzip, file size", color="#E0A030")
    ax.axhline(8, color="#64748B", lw=0.8, ls=":")
    ax.plot([0.55, 1.45], [4, 4], color="black", lw=1.4, ls="--")
    ax.text(1.46, 4.02, "4 bits: the best\nany code can do", fontsize=7.5, va="center")
    ax.text(len(names) - 0.55, 8.1, "8 bits: no compression", ha="right", fontsize=8, color="#64748B")
    ax.set_xticks(x, names)
    ax.set_ylabel("bits per byte (lower is better)")
    ax.set_ylim(0, 9.5)
    ax.set_title("English leaves room to compress, random digits hardly any")
    ax.set_xlim(-0.6, 1.95)
    ax.legend(frameon=False, loc="upper left", fontsize=8, bbox_to_anchor=(0, 0.83))
    fig.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------------------
# Part 2: covariance, PCA, effective rank
# ----------------------------------------------------------------------------------------------


# Ordinary words of four kinds, all in lower case. GPT-2 cuts most of them into several tokens.
WORDS = {
    "animal": """cat dog horse cow pig sheep goat lion tiger bear wolf fox rabbit mouse rat squirrel deer elephant giraffe zebra monkey gorilla
 kangaroo koala panda camel donkey hedgehog badger otter beaver seal dolphin whale shark salmon trout eagle hawk owl crow pigeon sparrow robin duck goose swan
 chicken turkey penguin ostrich flamingo parrot frog toad lizard snake crocodile turtle spider beetle ant bee wasp butterfly moth snail worm""",
    "food": """bread cheese butter milk cream yoghurt egg bacon ham sausage steak beef pork rice pasta noodle pizza burger sandwich soup salad
 potato tomato onion garlic carrot cabbage lettuce spinach broccoli cauliflower cucumber pumpkin mushroom bean pea corn apple pear plum peach cherry grape
 orange lemon lime banana mango pineapple strawberry raspberry blueberry melon coconut almond walnut peanut honey sugar chocolate biscuit cake pie pancake omelette muffin""",
    "job": """teacher doctor nurse lawyer judge farmer baker butcher chef waiter plumber electrician carpenter builder painter engineer architect pilot
 driver sailor soldier officer detective firefighter dentist surgeon pharmacist scientist professor librarian journalist editor author poet actor singer dancer musician drummer
 pianist composer photographer designer tailor hairdresser barber cleaner janitor gardener shepherd fisherman miner welder mechanic programmer accountant banker cashier secretary manager referee coach astronaut""",
    "feeling": """happy sad angry afraid anxious calm bored proud ashamed jealous lonely nervous excited curious confused surprised tired grateful guilty
 hopeful hopeless cheerful miserable furious frightened scared worried relaxed ecstatic joyful gloomy grumpy envious bitter disgusted disappointed embarrassed
 amused annoyed irritated frustrated shocked stunned amazed astonished puzzled bewildered shy timid brave confident insecure content satisfied restless impatient
 homesick nostalgic melancholy depressed optimistic pessimistic sleepy exhausted hungry thirsty""",
}
WORDS = {kind: text.split() for kind, text in WORDS.items()}
KINDS = list(WORDS)
KIND_COLOURS = ["#147D7E", "#E0A030", "#7C4DBA", "#C73E3A"]


def word_list() -> tuple[list[str], np.ndarray]:
    """All the words, and the kind of each one: 0 animal, 1 food, 2 job, 3 feeling."""
    return [w for kind in KINDS for w in WORDS[kind]], np.repeat(np.arange(4), [len(WORDS[kind]) for kind in KINDS])


def count_tokens(tokenizer, words: list[str]) -> np.ndarray:
    """Into how many tokens GPT-2 cuts each word."""
    return np.array([len(tokenizer(w)["input_ids"]) for w in words])


@t.no_grad()
def word_vectors(model, tokenizer, words: list[str], front: str | list[str] = "", layer: int = 6, batch_size: int = 66) -> t.Tensor:
    """One row per word: the 768 numbers GPT-2 Small holds for the word's last token halfway through, after 6 of its 12
    layers. Every word is a text of its own. `front` goes in front of it: one string for all words, or one per word. The
    word itself is always cut into the same tokens, whatever stands in front."""
    fronts = [front] * len(words) if isinstance(front, str) else list(front)
    assert len(fronts) == len(words), f"{len(words)} words but {len(fronts)} fronts"
    ids = [(tokenizer(f)["input_ids"] if f else []) + tokenizer(w)["input_ids"] for f, w in zip(fronts, words)]
    rows = []
    for start in range(0, len(ids), batch_size):
        batch = ids[start : start + batch_size]
        longest = max(map(len, batch))
        # GPT-2 only looks backwards, so filling up on the right changes nothing at the positions we read.
        tokens = t.tensor([row + [tokenizer.eos_token_id] * (longest - len(row)) for row in batch], device=model.device)
        hidden = model(tokens, output_hidden_states=True).hidden_states[layer]
        rows.append(hidden[t.arange(len(batch)), t.tensor([len(row) - 1 for row in batch])].double().cpu())
    return t.cat(rows)


@t.no_grad()
def lengths_along_text(model, tokenizer, text: str, layer: int = 6) -> tuple[list[str], t.Tensor]:
    """The tokens of `text`, and the length of the vector GPT-2 holds for each of them after `layer` layers."""
    ids = tokenizer(text)["input_ids"]
    hidden = model(t.tensor([ids], device=model.device), output_hidden_states=True).hidden_states[layer][0]
    return [tokenizer.decode(i) for i in ids], hidden.double().norm(dim=-1).cpu()


@t.no_grad()
def vector_length(model, tokenizer, word: str, front: str = "", places: list[int] | None = None, layer: int = 6) -> float:
    """Length of the vector GPT-2 holds for the last token of `front + word` after `layer` layers. `places` are the place
    numbers we tell GPT-2 its tokens have; left out, they are the true ones: 0, 1, 2, ..."""
    ids = (tokenizer(front)["input_ids"] if front else []) + tokenizer(word)["input_ids"]
    places = list(range(len(ids))) if places is None else places
    assert len(places) == len(ids), f"{len(ids)} tokens but {len(places)} place numbers"
    out = model(t.tensor([ids], device=model.device), position_ids=t.tensor([places], device=model.device), output_hidden_states=True)
    return out.hidden_states[layer][0, -1].double().norm().item()


def half_split(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Two random halves of the row numbers 0 to n - 1: one to fit on, one to test on."""
    order = np.random.default_rng(seed).permutation(n)
    return order[: n // 2], order[n // 2 :]


def probe_accuracy(features, labels: np.ndarray, train: np.ndarray, test: np.ndarray) -> float:
    """Share of the `test` rows whose label a linear probe gets right. The probe is scikit-learn's logistic regression,
    fitted on the `train` rows only, with every feature scaled to standard deviation 1 on those rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features = np.asarray(features)
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(features[train], labels[train])
    return float(probe.score(features[test], labels[test]))


def _scatter_words(ax, coords, shares, kinds: np.ndarray) -> None:
    for k, kind in enumerate(KINDS):
        ax.scatter(*np.asarray(coords)[kinds == k, :2].T, s=12, color=KIND_COLOURS[k], alpha=0.75, label=kind)
    ax.set_xlabel(f"component 1 ({100 * shares[0]:.1f}% of the variance)")
    ax.set_ylabel(f"component 2 ({100 * shares[1]:.2g}%)")


def plot_words(coords, shares, kinds: np.ndarray) -> None:
    """The words along their first two principal components, coloured by kind. `shares` are the variance shares."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    _scatter_words(ax, coords, shares, kinds)
    ax.set_title(f"{len(coords)} words in GPT-2 Small, first two principal components")
    ax.legend(frameon=False, loc="center", title="kind of word")
    fig.tight_layout()
    plt.show()


def plot_word_story(before: tuple, after: tuple, kinds: np.ndarray, ks: list[int], curves: dict[str, np.ndarray]) -> None:
    """The section's figure. Left and middle: the same words along their first two components, alone and with a newline in
    front; `before` and `after` are (coords, shares). Right: how well a probe that sees only the first k directions tells the
    four kinds apart. `curves` maps a name to accuracies of shape (splits, len(ks))."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (coords, shares), title in zip(axes, (before, after), ("The words alone", "The same words, one newline in front")):
        _scatter_words(ax, coords, shares, kinds)
        ax.set_title(title)
    axes[0].legend(frameon=False, loc="center")
    styles = [("#C73E3A", "-", "o"), ("#147D7E", "-", "o"), ("#64748B", "--", "s"), ("#E0A030", ":", "^")]
    for (name, runs), (colour, line, marker) in zip(curves.items(), styles):
        axes[2].plot(ks, runs.mean(0), color=colour, ls=line, marker=marker, ms=4, label=name)
        axes[2].fill_between(ks, runs.min(0), runs.max(0), color=colour, alpha=0.12, lw=0)
    axes[2].axhline(0.25, color="grey", lw=0.8, ls=":")
    axes[2].text(ks[-1], 0.255, "chance", ha="right", va="bottom", fontsize=8, color="grey")
    axes[2].set_xscale("log")
    axes[2].set_xticks(ks, [str(k) for k in ks])
    axes[2].minorticks_off()
    axes[2].set_ylim(0.1, 1.0)
    axes[2].set_xlabel("directions the probe may use (k)")
    axes[2].set_ylabel("kind of a new word, share right")
    axes[2].set_title("What the first k directions know")
    axes[2].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    fig.tight_layout()
    plt.show()


def hidden_label_dataset(n: int = 400, d: int = 5, seed: int = 0, shift: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """A dataset whose label lives in a quiet direction.

    One direction is loud (standard deviation 4) but has nothing to do with the label. Three are quiet noise
    (standard deviation 0.5). One is very quiet (standard deviation 0.1) and moves by -`shift` or +`shift` with the label.
    The five directions are rotated by a random orthogonal matrix, so no single coordinate gives anything away."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    stds = np.array([4.0] + [0.5] * (d - 2) + [0.1])
    Z = rng.normal(size=(n, d)) * stds
    Z[:, -1] += shift * (2 * y - 1)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return Z @ Q.T, y


def correlated_features(n: int = 1000, d: int = 64, latent: int = 5, seed: int = 0) -> np.ndarray:
    """Features that move together: `latent` hidden factors, mixed into `d` features, plus a little noise."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, latent)) @ rng.normal(size=(latent, d)) + 0.3 * rng.normal(size=(n, d))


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


def joint_probs(P_cond: t.Tensor) -> t.Tensor:
    """One probability per pair of points: average p(j | i) and p(i | j), then divide by n so that the whole matrix adds up to 1."""
    return (P_cond + P_cond.T) / (2 * len(P_cond))


def pca_start(X: t.Tensor) -> t.Tensor:
    """The first two principal components of X, scaled to standard deviation 1: where the map's points start."""
    centred = X - X.mean(0)
    Y = centred @ t.linalg.svd(centred, full_matrices=False).Vh[:2].T
    return Y / Y.std()


def fit_map(P: t.Tensor, X: t.Tensor, loss_fn: Callable, steps: int = 500, lr: float = 0.5) -> np.ndarray:
    """Draw a map: start from the first two principal components of X and move the points with Adam until `loss_fn(P, Y)`
    is small. `P` holds one probability per pair, as `joint_probs` returns them."""
    Y = pca_start(X).clone().requires_grad_(True)
    optimizer = t.optim.Adam([Y], lr=lr)
    for step in range(steps):
        optimizer.zero_grad()
        loss = loss_fn(P, Y)
        assert t.isfinite(loss), f"the loss is {loss.item()} at step {step}"
        loss.backward()
        optimizer.step()
    return Y.detach().numpy()


def plot_size_test(own_map: np.ndarray, shared_map: np.ndarray, y: np.ndarray, true: list[float], own: list[float], shared: list[float]) -> None:
    """Left and middle: the three clusters mapped with one width per point and with one width for all. Right: how much wider
    than B cluster A is drawn, against how much wider it is in the data."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, Z, title in ((axes[0], own_map, "Each point has its own width"), (axes[1], shared_map, "One width for all points")):
        for k in range(3):
            ax.scatter(*Z[y == k].T, s=6, c=COLOURS[k], label=CLUSTER_NAMES[k])
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{title}\nA is drawn {cluster_stats(Z, y)[0]:.2f}x as wide as B", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, markerscale=2, loc="upper center", bbox_to_anchor=(1.05, -0.02), ncol=3)
    axes[2].plot(true, true, color="grey", ls=":", label="a faithful map")
    axes[2].plot(true, shared, color="#C73E3A", marker="o", label="one width for all points")
    axes[2].plot(true, own, color="#147D7E", marker="o", label="each point its own width")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xticks(true, [f"{v:.0f}" for v in true])
    axes[2].set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    axes[2].minorticks_off()
    axes[2].set_xlabel("in the data, A is this many times wider than B")
    axes[2].set_ylabel("in the map")
    axes[2].set_title("Does the map notice how small B is?")
    axes[2].legend(frameon=False, fontsize=8, loc="upper left")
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


def plot_probe_vs_examples(ns: list[int], accuracy: dict[str, np.ndarray], norms: np.ndarray, d: int) -> None:
    """Left: held-out accuracy of ridge probes against the number of training examples; `accuracy` maps a name to an array of
    shape (repeats, len(ns)), drawn as mean and 95% interval of the mean. Right: median length of the unpenalised weights."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    styles = [("#C73E3A", "-", "o"), ("#147D7E", "-", "o"), ("#64748B", "--", "s")]
    for (name, runs), (colour, line, marker) in zip(accuracy.items(), styles):
        mean, half = runs.mean(0), 1.96 * runs.std(0, ddof=1) / math.sqrt(len(runs))
        axes[0].plot(ns, mean, color=colour, ls=line, marker=marker, ms=4, label=name)
        axes[0].fill_between(ns, mean - half, mean + half, color=colour, alpha=0.2, lw=0)
    axes[0].axhline(0.5, color="grey", lw=0.8, ls=":")
    axes[0].set_ylabel("accuracy on words it never saw")
    axes[0].set_title(f"A probe on {d} of GPT-2's 768 numbers")
    axes[0].set_ylim(0.4, 1.0)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].plot(ns, norms, color="#C73E3A", marker="o", ms=4)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("length of the weight vector (log scale)")
    axes[1].set_title("The weights of the probe without a penalty")
    for ax in axes:
        ax.set_xlabel("training words")
    fig.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------------------
# Part 5: bootstrap, Monte Carlo standard errors, permutation nulls
# ----------------------------------------------------------------------------------------------


N_EXAMPLES, N_TRAIN = 160, 60


def _probe_worlds(n_worlds: int, n: int, rng: np.random.Generator, d: int = 20, strength: float = 1.5) -> tuple[t.Tensor, t.Tensor]:
    """`n_worlds` datasets of `n` examples with `d` Gaussian features. The label (-1 or +1) leans on one direction, the same
    one in every dataset."""
    direction = np.random.default_rng(0).normal(size=d)
    direction /= np.linalg.norm(direction)
    X = rng.normal(size=(n_worlds, n, d))
    return t.tensor(X), t.tensor(np.where(X @ direction * strength + rng.normal(size=(n_worlds, n)) > 0, 1.0, -1.0))


def _fit_ridge(X: t.Tensor, y: t.Tensor, lam: float = 1.0) -> tuple[t.Tensor, t.Tensor]:
    """The ridge probe of Part 4 for a whole batch of datasets at once: X is (batch, n, d), y is (batch, n)."""
    x_mean, y_mean = X.mean(1, keepdim=True), y.mean(1, keepdim=True)
    X_c = X - x_mean
    w = t.linalg.solve(X_c.mT @ X_c + lam * t.eye(X.shape[-1], dtype=X.dtype), X_c.mT @ (y - y_mean)[..., None])
    return w, y_mean - (x_mean @ w)[..., 0]


def probe_studies(n_studies: int, n_splits: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """`n_studies` people run the same small study, each on 160 examples of their own. Each one splits those examples
    `n_splits` times at random into 60 to train a ridge probe on and 100 to test it on. Returns

    - the test accuracy of every split, shape (n_studies, n_splits);
    - for everybody's first split, whether each of its 100 test examples was right (1.0) or wrong (0.0);
    - the truth they are all after: the accuracy of such a probe, trained on 60 fresh examples, on endless new examples
      (measured with every study's first ten probes on 20,000 new examples)."""
    rng = np.random.default_rng(seed)
    X, y = _probe_worlds(n_studies, N_EXAMPLES, rng)
    X_new, y_new = _probe_worlds(1, 20_000, rng)
    accuracy, truths, first = np.zeros((n_studies, n_splits)), [], None
    for k in range(n_splits):
        order = np.random.default_rng(k).permutation(N_EXAMPLES)
        train, test = order[:N_TRAIN], order[N_TRAIN:]
        w, b = _fit_ridge(X[:, train], y[:, train])
        right = ((X[:, test] @ w)[..., 0] + b).sign() == y[:, test]
        accuracy[:, k] = right.double().mean(1).numpy()
        if k == 0:
            first = right.double().numpy()
        if k < 10:
            truths.append(((X_new[0] @ w[..., 0].T + b.T).sign() == y_new[0][:, None]).double().mean().item())
    return accuracy, first, float(np.mean(truths))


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


def plot_hit_rates(intervals: dict[str, np.ndarray], truth: float, hit_rates: dict[str, float], n_show: int = 40) -> None:
    """The intervals of the first `n_show` studies for each way of making them, coloured by whether they contain the truth.
    `intervals` maps a name to an array of shape (n_studies, 2)."""
    fig, axes = plt.subplots(1, len(intervals), figsize=(4.4 * len(intervals), 4.2), sharex=True, sharey=True)
    for ax, (name, ends) in zip(np.atleast_1d(axes), intervals.items()):
        for row, (low, high) in enumerate(ends[:n_show]):
            ax.plot([low, high], [row, row], lw=2.2, color="#147D7E" if low <= truth <= high else "#C73E3A")
        ax.axvline(truth, color="black", lw=1)
        ax.set_title(f"{name}\ncontains the truth in {hit_rates[name]:.0%} of {len(ends)} studies", fontsize=10)
        ax.set_xlabel("accuracy of the probe")
        ax.set_yticks([])
    np.atleast_1d(axes)[0].set_ylabel(f"the first {n_show} studies")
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
