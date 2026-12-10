"""Plumbing for [11.6] Feature Manifolds: data, model loading, batching loops and plots.

The methods the lesson teaches (distances, neighbour scores, clustering, probes) are written by you in the notebook.
Functions here that need one of them take it as an argument.

Data (in `data/`):
- `cities.csv`: 975 cities in 164 countries from GeoNames' `cities15000` dump (CC BY 4.0, https://www.geonames.org),
  downloaded 2026-12-10. Up to 10 cities per country with at least 150,000 people, largest first, dropping any city
  whose name is shared by another city with at least a fifth of its population (so "Paris" means one place).
- `people.csv`: 524 people from Wikidata (CC0, https://www.wikidata.org), queried 2026-12-10: humans with a date of
  death after 500 BCE and at least 80 Wikipedia sitelinks, with a unique English label; at most 30 per century of
  death, most sitelinks first, so the 20th century doesn't swamp the rest.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F

DATA = Path(__file__).resolve().parent / "data"

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SAE_REPO = "jbloom/GPT2-Small-SAEs-Reformatted"
SAE_REVISION = "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"
PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
MISTRAL_ID = "mistralai/Mistral-7B-v0.1"
MISTRAL_REVISION = "27d67f1b5f57dc0953326b2601d68371d40ea8da"

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


# --- models ------------------------------------------------------------------------------------------------------------


def load_gpt2(device):
    """GPT-2 Small at its pinned revision, as a HookedTransformer."""
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return HookedTransformer.from_pretrained(
        "gpt2-small",
        hf_model=AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_REVISION),
        tokenizer=AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION),
        device=device,
    )


class ResidualSAE:
    """One of Joseph Bloom's ReLU SAEs on GPT-2 Small's residual stream (24,576 latents, at `blocks.L.hook_resid_pre`)."""

    def __init__(self, layer: int, device):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        self.layer = layer
        self.hook_name = f"blocks.{layer}.hook_resid_pre"
        path = hf_hub_download(SAE_REPO, f"{self.hook_name}/sae_weights.safetensors", revision=SAE_REVISION)
        weights = load_file(path)
        self.W_enc = weights["W_enc"].to(device)  # (d_model, d_sae)
        self.W_dec = weights["W_dec"].to(device)  # (d_sae, d_model)
        self.b_enc = weights["b_enc"].to(device)  # (d_sae,)
        self.b_dec = weights["b_dec"].to(device)  # (d_model,)
        self.d_sae = self.W_dec.shape[0]

    def encode(self, x: t.Tensor) -> t.Tensor:
        return F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)


def load_mistral():
    """Mistral 7B at 11.1's pinned revision, in bfloat16 on the GPU (about 14.5 GB the first time, then cached)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MISTRAL_ID, revision=MISTRAL_REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MISTRAL_ID, revision=MISTRAL_REVISION, dtype=t.bfloat16, attn_implementation="sdpa"
    )
    return tokenizer, model.to("cuda").eval()


# --- data --------------------------------------------------------------------------------------------------------------


def load_cities() -> pd.DataFrame:
    return pd.read_csv(DATA / "cities.csv", keep_default_na=False)  # "NA" is North America, not a missing value


def load_people() -> pd.DataFrame:
    return pd.read_csv(DATA / "people.csv", keep_default_na=False)


def pile_windows(tokenizer, n_windows: int, context: int = 128, skip: int = 0) -> t.Tensor:
    """`n_windows` windows of `context` tokens from the pinned pile-10k, one per document (after skipping the first
    `skip` usable documents), each starting with BOS."""
    from datasets import load_dataset

    texts = load_dataset("NeelNanda/pile-10k", split="train", revision=PILE_REVISION)["text"]
    rows = []
    for text in texts:
        ids = tokenizer(text, truncation=True, max_length=context - 1)["input_ids"]
        if len(ids) == context - 1:
            rows.append([tokenizer.bos_token_id, *ids])
        if len(rows) == skip + n_windows:
            break
    return t.tensor(rows[skip:])


def group_folds(groups: list, n_folds: int = 4, seed: int = 0) -> t.Tensor:
    """Assign every row a fold 0..n_folds-1 so that all rows of a group share a fold (groups dealt out in random order).

    With countries as groups, a probe tested on fold f never saw any city of that fold's countries.
    """
    names = sorted(set(groups))
    order = t.randperm(len(names), generator=t.Generator().manual_seed(seed)).tolist()
    fold_of = {names[i]: j % n_folds for j, i in enumerate(order)}
    return t.tensor([fold_of[g] for g in groups])


def sphere(lat: t.Tensor, lon: t.Tensor) -> t.Tensor:
    """Latitude and longitude in degrees -> points on the unit sphere (so straight-line distance respects the globe)."""
    lat, lon = lat.double() * math.pi / 180, lon.double() * math.pi / 180
    return t.stack([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], dim=-1)


# --- Part 2: running GPT-2 and the SAE over a corpus -------------------------------------------------------------------


def token_labels(model, tokens: t.Tensor, words: list[str]) -> t.Tensor:
    """For each token of `tokens` (flattened): the index of the word in `words` it spells (ignoring a leading space and
    case is *not* ignored), or -1."""
    lookup = {}
    for i, word in enumerate(words):
        for variant in (word, " " + word):
            ids = model.tokenizer.encode(variant, add_special_tokens=False)
            if len(ids) == 1:
                lookup[ids[0]] = i
    flat = tokens.flatten().tolist()
    return t.tensor([lookup.get(token, -1) for token in flat])


@t.inference_mode()
def word_token_ids(model, words: list[str]) -> t.Tensor:
    """The single-token ids that spell any of `words`, with or without a leading space."""
    ids = [model.tokenizer.encode(variant, add_special_tokens=False) for word in words for variant in (word, " " + word)]
    return t.tensor([i[0] for i in ids if len(i) == 1])


@t.inference_mode()
def cluster_activations_over_corpus(sae_acts_for_tokens, model, sae, windows: t.Tensor, clusters: dict[str, t.Tensor],
                                    always_keep: t.Tensor | None = None, batch_size: int = 256) -> dict[str, dict[str, t.Tensor]]:
    """Run the corpus through `sae_acts_for_tokens`, once per batch, for every cluster at once.

    Returns, for each named cluster, the activations of its latents at the tokens where at least one of them is on, and
    at every token whose id is in `always_keep` (on or not): `acts` of shape (n_kept, cluster_size), plus those tokens'
    ids and flat indices.
    """
    names = list(clusters)
    all_latents = t.cat([clusters[name] for name in names])
    bounds = np.cumsum([0] + [len(clusters[name]) for name in names])
    out = {name: {"acts": [], "tokens": [], "index": []} for name in names}
    device = sae.W_dec.device
    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size].to(device)
        acts = sae_acts_for_tokens(model, sae, batch, all_latents)
        flat_index = t.arange(batch.numel(), device=device) + start * batch.shape[1]
        for k, name in enumerate(names):
            own = acts[:, bounds[k] : bounds[k + 1]]
            on = (own > 0).any(-1)
            if always_keep is not None:
                on |= t.isin(batch.flatten(), always_keep.to(device))
            out[name]["acts"].append(own[on].float().cpu())
            out[name]["tokens"].append(batch.flatten()[on].cpu())
            out[name]["index"].append(flat_index[on].cpu())
    return {name: {key: t.cat(value) for key, value in entry.items()} for name, entry in out.items()}


def address_cluster(model, sae, labels: t.Tensor, words: list[str], min_size: int = 3, max_size: int = 100) -> int:
    """The cluster whose latents respond most to `words` relative to the rest of a short sentence that lists them.

    This is how we look a cluster up once it has been found: the clustering itself never sees a word.
    """
    text = " ".join(f"on {word}," for word in words)
    tokens = model.to_tokens(text)
    strs = model.to_str_tokens(text)
    is_word = t.tensor([s.strip() in words for s in strs])
    is_word[0] = False
    with t.inference_mode():
        _, cache = model.run_with_cache(tokens, names_filter=sae.hook_name, stop_at_layer=sae.layer + 1)
        acts = sae.encode(cache[sae.hook_name][0]).cpu()
    response = acts[is_word].mean(0) - acts[1:][~is_word[1:]].mean(0)
    sizes = t.bincount(labels)
    eligible = (sizes[labels] >= min_size) & (sizes[labels] <= max_size)
    score = t.zeros(len(sizes)).index_add_(0, labels[eligible], response[eligible])
    return int(score.argmax())


def top_tokens(model, tokens: t.Tensor, n: int = 12) -> list[tuple[str, int]]:
    return [(model.tokenizer.decode([tok]), count) for tok, count in Counter(tokens.tolist()).most_common(n)]


def class_centroids(points: t.Tensor, labels: t.Tensor, n_classes: int) -> t.Tensor:
    """Mean of the points with each label 0..n_classes-1 (labels of -1 are ignored)."""
    return t.stack([points[labels == c].mean(0) for c in range(n_classes)])


# --- Part 3: Mistral ---------------------------------------------------------------------------------------------------


def standardize(train: t.Tensor, *others: t.Tensor) -> list[t.Tensor]:
    """Centre and scale every feature with the training set's mean and standard deviation."""
    mean, std = train.mean(0), train.std(0) + 1e-6
    return [(x - mean) / std for x in (train, *others)]


def choose_lambda(ridge_probe, r2_score, X: t.Tensor, Y: t.Tensor, groups: list, grid=(1e1, 1e2, 1e3, 1e4, 1e5),
                  seed: int = 0) -> float:
    """Pick ridge's penalty on one fold of groups, held out from the other three (mean R^2 over the targets)."""
    val = group_folds(groups, 4, seed) == 0
    Xtr, Xval = standardize(X[~val].double(), X[val].double())
    scores = {}
    for lam in grid:
        w, b = ridge_probe(Xtr, Y[~val].double(), lam)
        scores[lam] = r2_score(Xval @ w + b, Y[val].double()).mean().item()
    return max(scores, key=scores.get)


def cross_val_predict(ridge_probe, X: t.Tensor, Y: t.Tensor, folds: t.Tensor, lam: float,
                      shuffle_seed: int | None = None) -> t.Tensor:
    """Held-out predictions for every row: for each fold, standardise with and fit on the other folds, predict this one.

    With `shuffle_seed`, each fit's training targets are shuffled first (the shuffled-label control).
    """
    pred = t.zeros(Y.shape, dtype=t.float64)
    for f in range(int(folds.max()) + 1):
        test = folds == f
        Xtr, Xte = standardize(X[~test].double(), X[test].double())
        Ytr = Y[~test].double()
        if shuffle_seed is not None:
            Ytr = Ytr[t.randperm(len(Ytr), generator=t.Generator().manual_seed(shuffle_seed + f))]
        w, b = ridge_probe(Xtr, Ytr, lam)
        pred[test] = Xte @ w + b
    return pred


def random_token_features(tokenizer, names: list[str], dim: int = 4096, seed: int = 0) -> t.Tensor:
    """A control that knows how each name is spelled but nothing else: every token gets a fixed random vector, and a
    name's feature is the mean of its tokens' vectors."""
    encoded = [tokenizer.encode(name, add_special_tokens=False) for name in names]
    vocab = sorted({tok for ids in encoded for tok in ids})
    g = t.Generator().manual_seed(seed)
    table = dict(zip(vocab, t.randn(len(vocab), dim, generator=g, dtype=t.float64)))
    return t.stack([t.stack([table[tok] for tok in ids]).mean(0) for ids in encoded])


def mlp_cross_val_predict(X: t.Tensor, Y: t.Tensor, folds: t.Tensor, hidden: int = 256, steps: int = 1500,
                          weight_decay: float = 1e-2, seed: int = 0) -> t.Tensor:
    """The same folds with a one-hidden-layer MLP instead of a linear probe: how much does a nonlinear readout add?"""
    device = "cuda" if t.cuda.is_available() else "cpu"
    pred = t.zeros(Y.shape, dtype=t.float64)
    for f in range(int(folds.max()) + 1):
        test = folds == f
        Xtr, Xte = standardize(X[~test].float(), X[test].float())
        mean, std = Y[~test].float().mean(0), Y[~test].float().std(0)
        Ytr = ((Y[~test].float() - mean) / std).to(device)
        t.manual_seed(seed + f)
        net = t.nn.Sequential(t.nn.Linear(X.shape[1], hidden), t.nn.GELU(), t.nn.Dropout(0.2),
                              t.nn.Linear(hidden, Y.shape[1])).to(device)
        opt = t.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=weight_decay)
        Xtr = Xtr.to(device)
        for _ in range(steps):
            loss = (net(Xtr) - Ytr).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with t.no_grad():
            pred[test] = (net(Xte.to(device)).cpu() * std + mean).double()
    return pred


def latents_active_on(model, sae, words: list[str], exclude: t.Tensor) -> t.Tensor:
    """Latents that are on at any of `words` in the lookup sentence (the pool the random control is drawn from)."""
    text = " ".join(f"on {word}," for word in words)
    strs = model.to_str_tokens(text)
    is_word = t.tensor([s.strip() in words for s in strs])
    is_word[0] = False
    with t.inference_mode():
        _, cache = model.run_with_cache(model.to_tokens(text), names_filter=sae.hook_name, stop_at_layer=sae.layer + 1)
        acts = sae.encode(cache[sae.hook_name][0]).cpu()
    active = (acts[is_word] > 0).any(0)
    active[exclude.cpu()] = False
    return active.nonzero().squeeze(-1)


# --- Bonus -------------------------------------------------------------------------------------------------------------


def ring_points(n: int, d: int = 16, noise: float = 0.02, seed: int = 0) -> tuple[t.Tensor, t.Tensor]:
    """Points on a unit circle in a random plane of R^d, plus isotropic noise; returns (points, angles)."""
    g = t.Generator().manual_seed(seed)
    theta = 2 * math.pi * t.rand(n, generator=g)
    plane = t.linalg.qr(t.randn(d, 2, generator=g)).Q.T
    return t.stack([theta.cos(), theta.sin()], 1) @ plane + noise * t.randn(n, d, generator=g), theta


# --- plots -------------------------------------------------------------------------------------------------------------

DAY_COLORS = plt.get_cmap("hsv")(np.linspace(0, 1, 8)[:7])
CONTINENT_COLORS = {"EU": "#1f77b4", "AS": "#d62728", "AF": "#ff7f0e", "NA": "#2ca02c", "SA": "#9467bd", "OC": "#8c564b"}
CONTINENT_NAMES = {"EU": "Europe", "AS": "Asia", "AF": "Africa", "NA": "North America", "SA": "South America", "OC": "Oceania"}


def label_points(ax, points: t.Tensor, labels: list[str], title: str) -> None:
    points = points.detach().cpu().numpy()
    ax.plot(*np.vstack([points, points[:1]]).T, color="#ced4da", lw=1, zorder=1)
    ax.scatter(points[:, 0], points[:, 1], c=DAY_COLORS[: len(points)], s=70, zorder=2)
    for point, label in zip(points, labels):
        ax.annotate(label, point, xytext=(6, 4), textcoords="offset points", fontsize=9)
    ax.set(title=title, aspect="equal", xticks=[], yticks=[])
    ax.margins(0.25)


def plot_cluster_rings(views: dict, days: list[str]) -> None:
    """Each cluster's weekday tokens and centroids on the plane of its centroids' top two principal components."""
    fig, axes = plt.subplots(1, len(views), figsize=(6.2 * len(views), 5.6), constrained_layout=True)
    for ax, (name, view) in zip(np.atleast_1d(axes), views.items()):
        tokens, labels, centroids = view["tokens"].numpy(), view["labels"].numpy(), view["centroids"].numpy()
        ax.scatter(tokens[:, 0], tokens[:, 1], c=DAY_COLORS[labels], s=7, alpha=0.35, lw=0)
        ring = np.vstack([centroids, centroids[:1]])
        ax.plot(ring[:, 0], ring[:, 1], color="#495057", lw=1.2, zorder=3)
        for k, (x, y) in enumerate(centroids):
            ax.scatter([x], [y], color=DAY_COLORS[k], s=120, edgecolor="black", zorder=4)
            ax.annotate(days[k][:3], (x, y), xytext=(7, 5), textcoords="offset points", fontsize=11, weight="bold", zorder=5)
        ax.set(title=f"{name}\nneighbour score {view['score']:.2f} (full space), separability {view['separability']:.2f} nats",
               xlabel="PC 1 of the day centroids", ylabel="PC 2", aspect="equal")
    fig.suptitle("GPT-2 layer 7: activations rebuilt from one SAE cluster, at weekday-name tokens (big dots: the day means)")
    plt.show()


def plot_signature(cities, coords, pred, pred_shuffled, best, layers, r2_city, r2_city_shuffled, r2_year,
                   r2_year_shuffled, r2_city_random, r2_year_random) -> None:
    """Top: the held-out map from the real probe and from the shuffled-label probe. Bottom: R^2 by layer with controls."""
    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    grid = fig.add_gridspec(2, 6, height_ratios=[1.15, 1])
    continents = cities["continent"].to_numpy()
    true = coords.numpy()
    for col, (p, title) in enumerate([(pred, "Linear probe"), (pred_shuffled, "Shuffled-label probe (control)")]):
        ax = fig.add_subplot(grid[0, 3 * col: 3 * col + 3])
        ax.scatter(true[:, 1], true[:, 0], s=6, color="#ced4da", zorder=1, label="true position")
        p = p.numpy()
        for code, color in CONTINENT_COLORS.items():
            m = continents == code
            ax.scatter(p[m, 1], p[m, 0], s=9, color=color, alpha=0.8, zorder=2, label=CONTINENT_NAMES[code])
        r2 = 1 - ((p - true) ** 2).sum(0) / ((true - true.mean(0)) ** 2).sum(0)
        ax.set(xlim=(-180, 180), ylim=(-60, 80), xlabel="longitude", ylabel="latitude", aspect="equal",
               title=f"{title}, layer {best}\nheld-out R²: latitude {r2[0]:.2f}, longitude {r2[1]:.2f}")
        if col == 0:
            ax.legend(fontsize=8, loc="lower left", markerscale=2)
    fig.suptitle("Grey: where each city is. Colour: where a probe that never saw a city of its country puts it "
                 "(4 folds of countries).")
    titles = ["latitude", "longitude", "year of death"]
    real = [r2_city[:, 0], r2_city[:, 1], r2_year[:, 0]]
    shuffled = [r2_city_shuffled[:, 0], r2_city_shuffled[:, 1], r2_year_shuffled[:, 0]]
    random_features = [r2_city_random[0], r2_city_random[1], r2_year_random[0]]
    low = min(-1.0, float(min(s.min() for s in shuffled)) - 0.1, min(float(r) for r in random_features) - 0.1)
    for col in range(3):
        ax = fig.add_subplot(grid[1, 2 * col: 2 * col + 2])
        ax.plot(layers, real[col].numpy(), "o-", color="#212529", label="Mistral, linear probe")
        ax.plot(layers, shuffled[col].numpy(), "o--", color="#adb5bd", label="shuffled labels")
        ax.axhline(float(random_features[col]), color="#e76f51", ls=":", label="random token features")
        ax.axhline(0, color="black", lw=0.6)
        ax.set(title=f"Held-out R², {titles[col]}", xlabel="layer", ylim=(low, 1.0))
        if col == 0:
            ax.legend(fontsize=8, loc="lower right")
    plt.show()


def plot_ring_tiling(theta: t.Tensor, acts: dict) -> None:
    fig, axes = plt.subplots(1, len(acts), figsize=(5.4 * len(acts), 3.6), constrained_layout=True)
    order = theta.argsort()
    angle = theta[order].numpy() * 180 / np.pi
    for ax, (n_latents, z) in zip(axes, acts.items()):
        z = z[order].numpy()
        peaks = np.argsort(z.argmax(0))
        colors = plt.get_cmap("hsv")(np.linspace(0, 1, z.shape[1] + 1)[:-1])
        for k, j in enumerate(peaks):
            ax.plot(angle, z[:, j], color=colors[k], lw=1.2)
        ax.set(title=f"{n_latents} latents ({z.shape[1]} alive)", xlabel="angle on the ring (degrees)",
               ylabel="latent activation", xticks=[0, 90, 180, 270, 360])
    fig.suptitle("Each curve is one live latent's activation around the ring")
    plt.show()


def plot_quiz_runs(q: dict, edges: dict, reference: dict, letter) -> None:
    names = [name for name in q if name in edges]
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 2.8), constrained_layout=True)
    for ax, name in zip(axes, names):
        value, e = q[name], edges[name]
        refs = [v for _, v in reference.get(name, [])]
        span = e[-1] - e[0]
        left = min(e[0] - (e[1] - e[0]), value, *refs) - 0.05 * span
        right = max(e[-1] + (e[-1] - e[-2]), value, *refs) + 0.05 * span
        bounds = [left, *e, right]
        for edge in e:
            ax.axvline(edge, color="#adb5bd", lw=0.8)
        for i in range(5):
            ax.text((bounds[i] + bounds[i + 1]) / 2, 0.9, "abcde"[i], ha="center", color="#6c757d", fontsize=10)
        for label, ref in reference.get(name, []):
            ax.plot([ref], [0.35], "D", color="#6c757d", ms=7)
            ax.annotate(label, (ref, 0.35), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8,
                        color="#6c757d")
        ax.plot([value], [0.6], "o", color="#c1121f", ms=10)
        ax.set(title=f"{name}: {value:.3f} ({letter(value, e)})", xlim=(left, right), ylim=(0, 1), yticks=[])
    plt.show()
