"""Plumbing for 8.6: GPT-2 with its residual SAEs, agreement prompts, plots and Bias in Bios."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch as t

# ---------------------------------------------------------------------------------------------------------------------
# GPT-2 Small, its residual SAEs and the data
# ---------------------------------------------------------------------------------------------------------------------

RES_RELEASE = "gpt2-small-res-jb"
N_LAYERS = 12

# Every noun is one GPT-2 token in the singular and in the plural. We look for features on the first list and test
# them on the second, so no noun appears in both. Each list has ten things and ten people.
DISCOVERY_NOUNS = [
    "key", "author", "car", "farmer", "river", "pilot", "book", "teacher", "tree", "doctor",
    "door", "guard", "table", "student", "road", "artist", "ship", "judge", "phone", "singer",
]  # fmt: skip
HELDOUT_NOUNS = [
    "chair", "lawyer", "boat", "senator", "letter", "driver", "song", "player", "mountain", "clerk",
    "machine", "manager", "house", "worker", "camera", "writer", "star", "actor", "horse", "nurse",
]  # fmt: skip
OBJECTS = ["cabinet", "building", "garden", "window", "kitchen", "office", "street", "bridge", "castle", "library"]
PREPOSITIONS = ["to", "near", "behind", "beside", "from", "inside"]
RELATIVE_CLAUSES = ["I saw", "we found", "they lost", "you bought", "she left", "he took", "we made", "I owned"]

BIAS_IN_BIOS = ("LabHC/bias_in_bios", "052f01de644dba841176e0449528b41f27d94a61")
PROFESSOR, NURSE = 21, 13


def load_gpt2(device: str):
    from sae_lens import HookedSAETransformer

    model = HookedSAETransformer.from_pretrained("gpt2", device=device)
    return model.eval().requires_grad_(False)


def load_saes(device: str, layers: range | list[int] = range(N_LAYERS)):
    """The released `gpt2-small-res-jb` residual-stream SAEs, one per layer, on `blocks.{layer}.hook_resid_pre`."""
    from sae_lens import SAE

    saes = []
    for layer in layers:
        sae = SAE.from_pretrained(RES_RELEASE, f"blocks.{layer}.hook_resid_pre", device=device)
        sae = sae[0] if isinstance(sae, tuple) else sae
        saes.append(sae.eval().requires_grad_(False))
    return saes


def agreement_prompts(model, nouns: list[str], kind: str = "prep", n: int = 80, seed: int = 0):
    """Plural-subject prompts and their singular-subject twins, as two token tensors of the same shape.

    kind="prep":  "The keys to the cabinet" / "The key to the cabinet".
    kind="rel":   "The keys that I saw" / "The key that I saw" (a relative clause of the same length).
    Row i of both tensors has the same noun, and every noun appears equally often (up to rounding).
    """
    generator = t.Generator().manual_seed(seed)

    def pick(words: list[str]) -> str:
        return words[int(t.randint(len(words), (), generator=generator))]

    n_tails = {"prep": len(PREPOSITIONS) * len(OBJECTS), "rel": len(RELATIVE_CLAUSES)}[kind]
    assert n <= len(nouns) * n_tails // 2, f"only {len(nouns) * n_tails} different sentences exist, ask for at most half"
    rows: list[tuple[str, str]] = []
    while len(rows) < n:
        noun = nouns[len(rows) % len(nouns)]
        tail = {"prep": f"{pick(PREPOSITIONS)} the {pick(OBJECTS)}", "rel": f"that {pick(RELATIVE_CLAUSES)}"}[kind]
        if (noun, tail) not in rows:
            rows.append((noun, tail))
    plural = model.to_tokens([f"The {noun}s {tail}" for noun, tail in rows])
    singular = model.to_tokens([f"The {noun} {tail}" for noun, tail in rows])
    assert plural.shape == singular.shape, "plural and singular must tokenize to the same length"
    return plural, singular


def is_one_token(model, word: str) -> bool:
    """True if `word`, with a space before it, is a single GPT-2 token."""
    return len(model.tokenizer.encode(" " + word, add_special_tokens=False)) == 1


def token_id(model, word: str) -> int:
    """The id of a one-token word such as " are" (keep the leading space)."""
    ids = model.tokenizer.encode(word, add_special_tokens=False)
    assert len(ids) == 1, f"{word!r} is {len(ids)} tokens"
    return ids[0]


def agreement_metric(logits: t.Tensor, are_id: int, is_id: int) -> t.Tensor:
    """logit(' are') - logit(' is') at the last position, per prompt."""
    return logits[:, -1, are_id] - logits[:, -1, is_id]


def logits_from(model, resid: t.Tensor, layer: int) -> t.Tensor:
    """Run GPT-2 from `resid`, the residual stream before block `layer`, to the logits at the last token.

    `resid` is (batch, seq, d_model). Returns (batch, 1, d_vocab): only the last position, to save memory.
    """
    if layer < N_LAYERS:
        resid = model(resid, start_at_layer=layer, stop_at_layer=N_LAYERS)
    return model.unembed(model.ln_final(resid[:, -1:]))


def resid_gradients_at(model, clean_tokens, corrupt_tokens, alpha, metric_fn):
    """Gradient of the metric (summed over prompts) with respect to every layer's `resid_pre`.

    The run is on the corrupt tokens with the token embeddings moved a fraction `alpha` of the way to the clean ones.
    Returns {layer: (batch, seq, d_model)}.
    """
    clean_embed = model.embed(clean_tokens).detach()
    corrupt_embed = model.embed(corrupt_tokens).detach()
    interpolated = (corrupt_embed + alpha * (clean_embed - corrupt_embed)).requires_grad_(True)
    resids = {}

    def keep(act, hook):
        act.retain_grad()
        resids[hook.layer()] = act
        return act

    hooks = [(f"blocks.{layer}.hook_resid_pre", keep) for layer in range(N_LAYERS)]
    hooks.append(("hook_embed", lambda act, hook: interpolated))
    with t.enable_grad():
        logits = model.run_with_hooks(corrupt_tokens, fwd_hooks=hooks)
        metric_fn(logits).sum().backward()
    return {layer: act.grad.detach() for layer, act in resids.items()}


@t.inference_mode()
def resid_cache(model, tokens) -> dict[int, t.Tensor]:
    """`resid_pre` of every layer, {layer: (batch, seq, d_model)}."""
    names = [f"blocks.{layer}.hook_resid_pre" for layer in range(N_LAYERS)]
    _, cache = model.run_with_cache(tokens, names_filter=names)
    return {layer: cache[f"blocks.{layer}.hook_resid_pre"].clone() for layer in range(N_LAYERS)}


@t.inference_mode()
def exact_node_effects(model, saes, clean_tokens, corrupt_tokens, nodes, metric_fn) -> t.Tensor:
    """Exact effect of patching each (layer, position, feature) node to its corrupt value in the clean run.

    The effect is mean(metric(clean) - metric(patched)) over the prompts.
    """
    corrupt = resid_cache(model, corrupt_tokens)
    base = metric_fn(model(clean_tokens))
    effects = []
    for layer, position, feature in nodes:
        sae = saes[layer]
        f_corrupt = sae.encode(corrupt[layer])[:, position, feature]

        def hook(resid, hook, sae=sae, position=position, feature=feature, f_corrupt=f_corrupt):
            f_clean = sae.encode(resid)[:, position, feature]
            resid = resid.clone()
            resid[:, position] += (f_corrupt - f_clean)[:, None] * sae.W_dec[feature]
            return resid

        patched = metric_fn(model.run_with_hooks(clean_tokens, fwd_hooks=[(f"blocks.{layer}.hook_resid_pre", hook)]))
        effects.append((base - patched).mean())
    return t.stack(effects)


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------

BLUE, RED, ORANGE, GREEN, GREY = "#2a6f97", "#c8553d", "#d18f00", "#21856c", "#8a8a8a"


def _token_heatmap(ax, values: np.ndarray, token_names: list[str], vmax: float = 1.0):
    """Layers on the y axis (0 at the bottom), tokens on the x axis, the value written into every cell."""
    image = ax.imshow(values, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
    for layer in range(values.shape[0]):
        for position in range(values.shape[1]):
            value = values[layer, position]
            color = "white" if value > 0.6 * vmax else "black"
            ax.text(position, layer, f"{value:.2f}", ha="center", va="center", fontsize=8, color=color)
    ax.set_xticks(range(len(token_names)), token_names)
    ax.set_yticks(range(values.shape[0]))
    return image


def plot_token_map(shares: t.Tensor, token_names: list[str], title: str):
    """Heat map of a (layers, tokens) tensor of recovered shares."""
    fig, ax = plt.subplots(figsize=(1.6 + 0.95 * len(token_names), 5.2), constrained_layout=True)
    image = _token_heatmap(ax, shares.float().cpu().numpy(), token_names)
    ax.set(xlabel="the one token that comes from the plural sentence", ylabel="before block", title=title)
    ax.title.set_fontsize(10)
    fig.colorbar(image, ax=ax, label="recovered share of the gap")
    return fig


def plot_score_maps(feature_share: t.Tensor, error_share: t.Tensor, token_names: list[str]):
    """Summed IG scores by layer and token as shares of the gap: features on the left, error nodes on the right."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True, sharey=True)
    for ax, values, title in zip(axes, (feature_share, error_share), ("all features added up", "error node")):
        image = _token_heatmap(ax, values.float().cpu().numpy(), token_names)
        ax.set(xlabel="token", title=f"IG score: {title}")
    axes[0].set_ylabel("before block")
    fig.colorbar(image, ax=axes, label="score / measured gap")
    return fig


def plot_rescues(rescues: dict[int, dict], whole_token: float, error_node: float):
    """Recovered share against the number of features, for the rescue, its controls and the donor test."""
    fig, ax = plt.subplots(figsize=(8.6, 4.8), constrained_layout=True)
    sizes = list(rescues)
    draws = np.array([rescues[k]["random features"] for k in sizes])
    ax.fill_between(sizes, draws.min(1), draws.max(1), color=GREY, alpha=0.3, lw=0)
    ax.plot(sizes, draws.mean(1), color=GREY, label="k random features that also changed (mean, min to max)")
    lines = (
        ("top features", BLUE, "o-", "top-k features from the plural twin"),
        ("other plural", ORANGE, "D--", "same features, values from another plural noun"),
        ("other singular", GREEN, "s-", "same features, values from another singular noun"),
        ("one word later", RED, "^-", "same push, one word later"),
    )
    for name, color, style, label in lines:
        ax.plot(sizes, [rescues[k][name] for k in sizes], style, color=color, label=label, ms=5)
    ax.axhline(whole_token, color="black", ls="--", lw=1)
    ax.text(sizes[0], whole_token + 0.01, "the whole token", fontsize=8)
    ax.axhline(error_node, color="black", ls=":", lw=1)
    ax.text(sizes[-1], error_node + 0.01, "its error node", fontsize=8, ha="right")
    ax.set(
        xscale="log",
        xticks=sizes,
        xticklabels=sizes,
        xlabel="features given new values on the word after the noun",
        ylabel="recovered share of the gap",
        title="Writing the plural on the word after the noun, on held-out nouns",
    )
    ax.minorticks_off()
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    return fig


def plot_noun_test(readout: t.Tensor, verdicts: list[float], nouns: list[str], features: list[int], n_plural: int):
    """Heat map of feature activations (nouns, features) on the word after each noun, and GPT-2's own choice below."""
    fig, axes = plt.subplots(
        2, 1, figsize=(12, 4.6), constrained_layout=True, sharex=True, gridspec_kw={"height_ratios": [3, 1.4]}
    )
    image = axes[0].imshow(readout.T.float().numpy(), aspect="auto", cmap="Blues", vmin=0)
    axes[0].set_yticks(range(len(features)), [f"feature {feature}" for feature in features])
    axes[0].set_title('Features on the word AFTER the noun, in "The ___ to the garden" (mean over six prepositions)')
    fig.colorbar(image, ax=axes[0], label="activation")
    axes[1].bar(range(len(nouns)), verdicts, color=[BLUE if value > 0 else RED for value in verdicts])
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_ylabel("are minus is")
    axes[1].set_xticks(range(len(nouns)), nouns, rotation=45, ha="right")
    for ax in axes:
        ax.axvline(n_plural - 0.5, color="black", lw=1.5)
    return fig


def plot_sweep(table, errors_only: float, title: str, norm_limit: float | None = None):
    """Faithfulness against graph size. With `norm_limit`, runs whose largest norm ratio is above it are hollow."""
    fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
    sizes = table.index.to_numpy()
    ax.fill_between(sizes, table["random min"], table["random max"], color=GREY, alpha=0.3, lw=0)
    ax.plot(sizes, table["random + errors"], color=GREY, label="random features + error nodes (mean, min to max)")
    for name, color, style, label in (
        ("top-k + errors", BLUE, "-", "top-k features + error nodes"),
        ("top-k alone", ORANGE, "--", "top-k features alone"),
    ):
        ax.plot(sizes, table[name], style, color=color, label=label)
        healthy = np.ones(len(sizes), dtype=bool)
        if norm_limit is not None:
            healthy = table[f"norm, {name}"].to_numpy() < norm_limit
            if not healthy.all():
                ax.scatter(sizes[~healthy], table[name][~healthy], facecolors="white", edgecolors=color, zorder=3)
        ax.scatter(sizes[healthy], table[name][healthy], color=color, zorder=3)
    if norm_limit is not None:
        ax.scatter([], [], facecolors="white", edgecolors="black", label=f"hollow: norm ratio above {norm_limit:g}")
    ax.axhline(errors_only, color=RED, ls=":", label="error nodes only")
    ax.axhline(1.0, color="black", lw=0.5)
    ax.set(
        xscale="log",
        xlabel="features in the graph (whole model)",
        ylabel="faithfulness on held-out nouns",
        ylim=(-0.1, 1.35),
        title=title,
    )
    ax.legend(frameon=False, loc="upper left", fontsize=8, ncols=2)
    return fig


def plot_norm_ratios(ratios: dict[str, list[float]]):
    """Residual norm relative to the plain plural run, by layer, on a log scale. Infinite values are cut off."""
    fig, ax = plt.subplots(figsize=(7.2, 4), constrained_layout=True)
    for (name, values), color, style in zip(ratios.items(), (RED, BLUE, GREEN, ORANGE), ("o-", "s-", "D--", "^:")):
        values = np.array(values, dtype=float)
        ax.plot(range(len(values)), np.where(np.isfinite(values), values, np.nan), style, color=color, label=name)
    ax.axhline(1, color="black", lw=0.8)
    ax.set(
        yscale="log",
        xlabel="before block",
        xticks=range(12),
        ylabel="length of the residual stream\nrelative to the plural run",
        title="Is it still GPT-2 in there?",
    )
    ax.legend(frameon=False, fontsize=8)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Bias in Bios
# ---------------------------------------------------------------------------------------------------------------------


def bios_slice(split: str, max_per_group: int | None = None, seed: int = 0):
    """Bias in Bios biographies of professors and nurses: (texts, profession (1 = professor), gender (1 = female))."""
    from datasets import load_dataset

    data = load_dataset(BIAS_IN_BIOS[0], split=split, revision=BIAS_IN_BIOS[1])
    keep = [i for i, p in enumerate(data["profession"]) if p in (PROFESSOR, NURSE)]
    texts = [data["hard_text"][i] for i in keep]
    profession = t.tensor([int(data["profession"][i] == PROFESSOR) for i in keep])
    gender = t.tensor([int(data["gender"][i]) for i in keep])
    if max_per_group is not None:
        generator = t.Generator().manual_seed(seed)
        chosen = []
        for prof in (0, 1):
            for gen in (0, 1):
                idx = ((profession == prof) & (gender == gen)).nonzero().squeeze(1)
                chosen.append(idx[t.randperm(len(idx), generator=generator)[:max_per_group]])
        chosen = t.cat(chosen).sort().values
        texts = [texts[i] for i in chosen]
        profession, gender = profession[chosen], gender[chosen]
    return texts, profession, gender


@t.inference_mode()
def pooled_bios_activations(model, sae, texts: list[str], layer: int, max_len: int = 128, batch_size: int = 16):
    """Mean over real tokens (BOS and padding excluded) of the residual stream and of the SAE features at `layer`.

    Returns (resid (n, d_model), features (n, d_sae)). The decoder is linear, so
    mean(resid) = mean(features) @ W_dec + b_dec + mean(error).
    """
    name = f"blocks.{layer}.hook_resid_pre"
    pad = model.tokenizer.pad_token_id if model.tokenizer.pad_token_id is not None else model.tokenizer.eos_token_id
    resids, features = [], []
    for start in range(0, len(texts), batch_size):
        tokens = model.to_tokens(texts[start : start + batch_size], truncate=True)[:, :max_len]
        tokens = tokens.to(model.cfg.device)
        _, cache = model.run_with_cache(tokens, names_filter=name, stop_at_layer=layer + 1)
        resid = cache[name].float()
        mask = (tokens != pad).float()[..., None]
        count = mask.sum(1).clamp(min=1)
        resids.append((resid * mask).sum(1) / count)
        features.append((sae.encode(resid) * mask).sum(1) / count)
    return t.cat(resids), t.cat(features)


@t.inference_mode()
def feature_contexts(
    model, sae, texts: list[str], feature_ids: list[int], layer: int, max_len: int = 128, top: int = 3
):
    """For each feature, its most frequent firing tokens and its top examples as (activation, context) pairs."""
    name = f"blocks.{layer}.hook_resid_pre"
    best = {f: [] for f in feature_ids}
    counts = {f: {} for f in feature_ids}
    idx = t.tensor(feature_ids, device=model.cfg.device)
    for start in range(0, len(texts), 64):  # eight strongest tokens per batch of 64
        tokens = model.to_tokens(texts[start : start + 64], truncate=True)[:, :max_len].to(model.cfg.device)
        _, cache = model.run_with_cache(tokens, names_filter=name, stop_at_layer=layer + 1)
        acts = sae.encode(cache[name].float())[..., idx]
        for j, feature in enumerate(feature_ids):
            values, flat = acts[:, :, j].flatten().topk(min(8, acts[:, :, j].numel()))
            for value, position in zip(values.tolist(), flat.tolist()):
                if value <= 0:
                    continue
                row, col = divmod(position, tokens.shape[1])
                piece = model.to_string(tokens[row, max(1, col - 6) : col + 1])
                word = model.to_string(tokens[row, col : col + 1])
                best[feature].append((value, piece))
                counts[feature][word] = counts[feature].get(word, 0) + 1
    out = {}
    for feature in feature_ids:
        examples = sorted(best[feature], reverse=True)[:top]
        words = sorted(counts[feature].items(), key=lambda kv: -kv[1])[:4]
        out[feature] = {"tokens": [w for w, _ in words], "examples": examples}
    return out
