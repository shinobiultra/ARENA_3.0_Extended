"""Plumbing for [6.2] Gemma Scope and Feature Steering: pinned model and SAE names, the prompt sets, hooks and plots.

The methods the lesson teaches (the SAE loader, the reconstruction report, feature selection, AUC and its null, direct
logit attribution, steering, ablation, the dose curve, the square of pushes and words and the activation shift) are the learner's own code
in the notebook. Everything here is bookkeeping around them.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch as t

CHAT_MODEL, CHAT_REVISION = "google/gemma-3-1b-it", "dcc83ea841ab6100d6b47a070329e1ba4cf78752"
BASE_MODEL, BASE_REVISION = "google/gemma-3-1b-pt", "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29"
SAE_REPOS = {"chat": "google/gemma-scope-2-1b-it", "base": "google/gemma-scope-2-1b-pt"}
SAE_REVISIONS = {"chat": "b0fa29457c3601df0a70c48a15534c738d7c10e0", "base": "b738dc06961818c011fb2e44a316352ca0f4e873"}
SAE_ARTIFACT = "resid_post/layer_13_width_16k_l0_small"
LAYER = 13
PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"


# --- the prompts ----------------------------------------------------------------------------------------------------

TECH_SUBJECTS = [
    "Python function", "SQL query", "PyTorch tensor", "REST API", "Git branch", "Docker container", "hash map", "binary search", "compiler", "database index",
    "neural network", "tokenizer", "GPU kernel", "load balancer", "unit test", "regular expression", "linked list", "web server", "cache", "message queue",
    "sorting algorithm", "type checker", "build script", "embedding model", "attention layer", "gradient optimizer", "file system", "network socket", "cron job", "garbage collector",
]
TECH_PREDICATES = [
    "validates its input before running", "reports an error when the types do not match", "stores intermediate results to avoid recomputation", "retries a failed request",
    "checks that the tensor shapes agree", "scales to a million records", "reads a configuration file at startup", "runs the tests before every release", "locks a shared resource",
    "parses a list of arguments", "compares two versions of a file", "logs every call with a timestamp", "limits the number of requests per second", "splits a batch across several devices",
    "frees memory after the last use", "rounds a float to a fixed precision", "encodes text as a sequence of integers", "detects when two records are duplicates", "orders items by their keys",
    "returns a result in constant time", "handles a missing value", "converts a string into an integer", "rejects malformed data", "copies a buffer without allocating", "serialises an object to JSON",
    "masks padding tokens", "computes a checksum of the payload", "batches small writes together", "raises an exception on overflow", "benchmarks two implementations",
]
NARRATIVE_SUBJECTS = [
    "lighthouse keeper", "child", "baker", "fisherman", "old gardener", "traveller", "shepherd", "painter", "ferry captain", "grandmother",
    "violinist", "young couple", "street musician", "beekeeper", "sailor", "innkeeper", "stray cat", "farmer", "poet", "ghost",
    "schoolteacher", "village doctor", "night watchman", "lost dog", "retired soldier", "quiet librarian", "boy with a kite", "weaver", "monk", "market seller",
]
NARRATIVE_PREDICATES = [
    "watches the rain fall on the green leaves", "walks home along the quiet shore at dusk", "listens to the wind in the tall grass", "lights a lantern as the evening festival begins",
    "remembers a summer long ago", "waits at the window for the snow to stop", "shares warm bread with a stranger", "follows a river up into the hills", "hums a soft song under the stars",
    "sits on the porch while the sun goes down", "gathers wildflowers before the storm", "wakes to the sound of church bells", "counts the boats returning to the harbour", "feels the first cold breath of autumn",
    "carries a letter across the frozen lake", "dances alone in an empty hall", "dreams of a house by the sea", "plants an apple tree beside the old wall", "laughs as the clouds drift over the hill",
    "finds a shell on the beach", "watches the moon rise over the marsh", "tells an old tale to the children", "walks barefoot through the morning dew", "rows out across the misty lake",
    "hangs washing in the warm afternoon breeze", "lingers at the gate after the guests have gone", "mends a net by the fire", "pauses to smell the lilacs", "greets the dawn on a quiet road", "listens to rain on the roof",
]
FRAMES = ["Explain how {x}.", "Describe how {x}.", "Write a concise note on how {x}."]


def _clauses(subjects: Sequence[str], predicates: Sequence[str]) -> list[str]:
    return [f"{'an' if s[0] in 'aeiou' and not s.startswith('unit') else 'a'} {s} {p}" for s in subjects for p in predicates]


def _clause(prompt: str) -> str:
    """The subject and what it does, without the instruction frame: "a baker counts the boats" for "Explain how a baker counts the boats."."""
    return prompt.split(" how ", 1)[1].removesuffix(".")


def make_prompt_sets(n_per_class: int = 40, n_near_miss: int = 10) -> dict:
    """Prompts for the lesson: discovery, held-out and quiz sets with `n_per_class` technical and narrative prompts each,
    and `n_near_miss` near misses.

    A technical prompt pairs a technical subject with a technical predicate ("a Python function validates its input
    before running"), a narrative one a scene-setting subject with a scene ("a baker watches the rain fall on the green
    leaves"). Both are wrapped in the same three instruction frames ("Explain how ...", "Describe how ...", "Write a
    concise note on how ..."), so the instruction cannot tell the classes apart. Every subject-predicate pair is used at
    most once, so no prompt appears in two sets. A near miss is a narrative subject doing a technical thing ("a baker
    logs every call with a timestamp").
    """
    rng = random.Random(0)
    technical = _clauses(TECH_SUBJECTS, TECH_PREDICATES)
    narrative = _clauses(NARRATIVE_SUBJECTS, NARRATIVE_PREDICATES)
    crossed = _clauses(NARRATIVE_SUBJECTS, TECH_PREDICATES)
    for pool in (technical, narrative, crossed):
        rng.shuffle(pool)

    def wrap(clauses: Sequence[str]) -> list[str]:
        return [FRAMES[i % len(FRAMES)].format(x=clause) for i, clause in enumerate(clauses)]

    sets, start = {}, 0
    for name in ("discovery", "heldout", "quiz"):
        sets[name] = {"technical": wrap(technical[start : start + n_per_class]), "narrative": wrap(narrative[start : start + n_per_class])}
        start += n_per_class
    sets["near_miss"] = wrap(crossed[:n_near_miss])
    return sets


def prompts_and_labels(split: dict) -> tuple[list[str], t.Tensor]:
    """All prompts of a split (technical first) and a bool tensor that is True for the technical ones."""
    prompts = split["technical"] + split["narrative"]
    return prompts, t.tensor([True] * len(split["technical"]) + [False] * len(split["narrative"]))


def same_phrases_two_subjects(tokenizer, n_subjects: int = 4, seed: int = 2) -> tuple[dict[str, list[str]], list[int]]:
    """Every technical phrase after `n_subjects` random technical and `n_subjects` random narrative subjects (prompts of one
    phrase stand together), and for each prompt how many tokens at its end belong to the phrase, the full stop included.
    Pairs of a subject and a phrase that occur in any set of `make_prompt_sets` are left out, the quiz and all 100 near
    misses included."""
    sets = make_prompt_sets(n_near_miss=100)
    taken = {_clause(p) for name in ("discovery", "heldout", "quiz") for kind in sets[name].values() for p in kind} | {_clause(p) for p in sets["near_miss"]}
    rng = random.Random(seed)
    prompts = {}
    for kind, subjects in (("technical", TECH_SUBJECTS), ("narrative", NARRATIVE_SUBJECTS)):
        fresh = {phrase: [clause for clause in _clauses(subjects, [phrase]) if clause not in taken] for phrase in TECH_PREDICATES}
        prompts[kind] = [f"Explain how {clause}." for phrase in TECH_PREDICATES for clause in rng.sample(fresh[phrase], n_subjects)]
    lengths = [len(tokenizer(f" {phrase}.", add_special_tokens=False)["input_ids"]) for phrase in TECH_PREDICATES for _ in range(n_subjects)]
    return prompts, lengths


# --- loading ----------------------------------------------------------------------------------------------------------


def load_gemma(kind: str, device: t.device):
    """The pinned Gemma 3 1B tokenizer (left-padded) and model, in bfloat16. `kind` is "chat" or "base"."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision = (CHAT_MODEL, CHAT_REVISION) if kind == "chat" else (BASE_MODEL, BASE_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=t.bfloat16).to(device).eval()
    model.requires_grad_(False)
    return tokenizer, model


def tokenize(tokenizer, prompts: Sequence[str], device: t.device, max_length: int = 48) -> dict[str, t.Tensor]:
    """Left-padded `input_ids` and `attention_mask` (every prompt starts with the beginning-of-sequence token)."""
    return tokenizer(list(prompts), return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)


def load_neutral_text(tokenizer, device: t.device, n_sequences: int = 64, length: int = 63) -> dict[str, t.Tensor]:
    """`n_sequences` windows of `length` tokens of ordinary web text (pinned pile-10k), each starting with the BOS token."""
    from datasets import load_dataset

    texts = load_dataset("NeelNanda/pile-10k", split="train", revision=PILE_REVISION)["text"]
    rows = []
    for text in texts:
        ids = tokenizer(text, truncation=True, max_length=length)["input_ids"]
        if len(ids) == length:
            rows.append(ids)
        if len(rows) == n_sequences:
            break
    ids = t.tensor(rows, device=device)
    return {"input_ids": ids, "attention_mask": t.ones_like(ids)}


def valid_mask(inputs: dict[str, t.Tensor]) -> t.Tensor:
    """True for the real tokens of each prompt, except the first one (the BOS token, whose residual stream is about ten
    times larger than any other and is left out of every measurement and every edit)."""
    real = inputs["attention_mask"].bool()
    first = real & (real.cumsum(1) == 1)
    return real & ~first


# --- running the model and editing its layer-13 residual stream --------------------------------------------------------


def _layer_output(model, layer: int):
    return model.model.layers[layer]


def _forward_kwargs(inputs: dict[str, t.Tensor]) -> dict[str, t.Tensor]:
    """The model's inputs, with positions counted from each prompt's first real token (so left padding changes nothing)."""
    positions = (inputs["attention_mask"].cumsum(1) - 1).clamp(min=0)
    return {**inputs, "position_ids": positions}


def residuals(model, inputs: dict[str, t.Tensor], layer: int = LAYER, chunk: int = 32) -> t.Tensor:
    """The residual stream after `layer` (float32, shape (batch, position, d_model)), without running the later layers."""
    outputs = []
    for start in range(0, inputs["input_ids"].shape[0], chunk):
        piece = {name: value[start : start + chunk] for name, value in inputs.items()}
        captured = {}

        def grab(_module, _inputs, output, captured=captured):
            captured["x"] = (output[0] if isinstance(output, tuple) else output).detach().float()
            raise _Stop

        handle = _layer_output(model, layer).register_forward_hook(grab)
        try:
            with t.no_grad():
                model.model(**_forward_kwargs(piece))
        except _Stop:
            pass
        finally:
            handle.remove()
        outputs.append(captured["x"])
    return t.cat(outputs)


class _Stop(Exception):
    """Raised inside a hook to stop the forward pass once the residual stream has been read."""


def _edit_hook(edit: Callable[[t.Tensor], t.Tensor] | None, mask: t.Tensor):
    def hook(_module, _inputs, output):
        if edit is None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        new = edit(hidden.float())
        new = t.where(mask[..., None], new, hidden.float()).to(hidden.dtype)  # padding and BOS are never edited
        return (new, *output[1:]) if isinstance(output, tuple) else new

    return hook


def last_logits(model, inputs: dict[str, t.Tensor], edit: Callable | None = None, layer: int = LAYER) -> t.Tensor:
    """The logits for the token after each prompt (float32, shape (batch, vocab)), with an optional edit of the layer-13
    residual stream: `edit` maps a (batch, position, d_model) float32 tensor to a new one."""
    handle = _layer_output(model, layer).register_forward_hook(_edit_hook(edit, valid_mask(inputs)))
    try:
        with t.no_grad():
            hidden = model.model(**_forward_kwargs(inputs)).last_hidden_state[:, -1]
            return model.lm_head(hidden).float()
    finally:
        handle.remove()


def mean_cross_entropy(model, inputs: dict[str, t.Tensor], edit_fn: Callable | None = None, layer: int = LAYER, chunk: int = 16) -> float:
    """Average next-token cross-entropy (in nats) of the model on `inputs`, with an optional edit of the layer-13 residual
    stream. `edit_fn(start, end)` returns the edit for prompts `start:end` (or None), because an edit that depends on the
    prompts (an ablation) has to be sliced with them. Positions are scored from the second real token on."""
    total, count = 0.0, 0
    for start in range(0, inputs["input_ids"].shape[0], chunk):
        piece = {name: value[start : start + chunk] for name, value in inputs.items()}
        edit = edit_fn(start, start + chunk) if edit_fn is not None else None
        handle = _layer_output(model, layer).register_forward_hook(_edit_hook(edit, valid_mask(piece)))
        try:
            with t.no_grad():
                logits = model(**_forward_kwargs(piece)).logits[:, :-1].float()
        finally:
            handle.remove()
        targets = piece["input_ids"][:, 1:]
        keep = valid_mask(piece)[:, 1:]
        nll = -t.log_softmax(logits, -1).gather(-1, targets[..., None])[..., 0]
        total += float((nll * keep).sum())
        count += int(keep.sum())
    return total / count


# --- SAE plumbing ---------------------------------------------------------------------------------------------------------


def jumprelu_encode(sae: dict[str, t.Tensor], resid: t.Tensor) -> t.Tensor:
    """A Gemma Scope JumpReLU encoder: a pre-activation counts as it is when it clears its feature's learned threshold, and
    as zero otherwise. (Built from scratch in [1.5.4] and used in [6.1].)"""
    pre = resid @ sae["w_enc"] + sae["b_enc"]
    return pre * (pre > sae["threshold"])


def decode(sae: dict[str, t.Tensor], feature_acts: t.Tensor) -> t.Tensor:
    """The SAE's reconstruction of the residual stream from its feature activations."""
    return feature_acts @ sae["w_dec"] + sae["b_dec"]


def prompt_feature_scores(feature_acts: t.Tensor, mask: t.Tensor) -> t.Tensor:
    """One score per prompt and feature: the largest activation over the prompt's real tokens (shape (prompt, feature))."""
    return (feature_acts * mask[..., None]).max(1).values


@t.no_grad()
def feature_activations(sae: dict[str, t.Tensor], resid: t.Tensor, chunk: int = 32) -> t.Tensor:
    """Feature activations of every token, computed in chunks of prompts (shape (prompt, position, feature))."""
    return t.cat([jumprelu_encode(sae, resid[i : i + chunk]) for i in range(0, resid.shape[0], chunk)])


def readable_token_ids(tokenizer, effects: t.Tensor, largest: bool, k: int = 6) -> list[int]:
    """The `k` most extreme tokens by `effects` that print as plain English words (skipping other scripts and fragments)."""
    chosen = []
    for token_id in effects.topk(5000, largest=largest).indices.tolist():
        text = tokenizer.decode([token_id])
        if len(text.strip()) >= 2 and text.isascii() and text.strip().isalpha():
            chosen.append(token_id)
        if len(chosen) == k:
            break
    return chosen


def density_matched_features(density: t.Tensor, feature: int, tolerance: float = 1.5) -> list[int]:
    """Every feature (except `feature`) that fires about as often as `feature`: density within a factor `tolerance`."""
    near = (density > density[feature] / tolerance) & (density < density[feature] * tolerance)
    near[feature] = False
    return near.nonzero().flatten().tolist()


def draw_features(features: Sequence[int], n: int, n_features: int = 16_384, seed: int = 0) -> list[int]:
    """`n` random ones of `features`. Each of the SAE's `n_features` has a fixed place in the queue, so when rounding adds a
    feature to the list or drops one, the others keep their places and the draw hardly ever changes."""
    place = np.random.default_rng(seed).random(n_features)
    return sorted(features, key=lambda f: place[f])[:n]


def random_directions(n: int, d_model: int, seed: int = 0) -> t.Tensor:
    """`n` random unit-length directions (rows), the same length as a decoder row."""
    generator = t.Generator().manual_seed(seed)
    return t.nn.functional.normalize(t.randn(n, d_model, generator=generator), dim=-1)


# --- plots ----------------------------------------------------------------------------------------------------------------

COLORS = {"feature": "#c0392b", "random feature": "#2471a3", "random direction": "#7f8c8d", "chat": "#c0392b", "base": "#2471a3"}


def plot_auc_with_null(auc: float, null: np.ndarray, matched_aucs: Sequence[float], near_miss_auc: float | None = None) -> None:
    """The held-out AUC of the selected feature against the 200-shuffle null and every feature of the same density."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(null, bins=24, color="#bbbbbb", label=f"shuffled labels ({len(null)} shuffles)")
    ax.axvline(auc, color=COLORS["feature"], lw=2.5, label=f"selected feature, held-out: {auc:.3f}")
    ax.plot(matched_aucs, [0.4] * len(matched_aucs), "v", color=COLORS["random feature"], ms=8, alpha=0.45, label=f"{len(matched_aucs)} features of the same density, held-out")
    if near_miss_auc is not None:
        ax.axvline(near_miss_auc, color="#d68910", lw=2, ls=":", label=f"selected feature, technical vs near misses: {near_miss_auc:.3f}")
    ax.set_xlabel("AUC for telling technical prompts from narrative ones")
    ax.set_ylabel("number of shuffles")
    ax.set_title("Held-out detection against the shuffled-label null")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_logit_effects(tokens_top: list[str], effects_top: list[float], tokens_bottom: list[str], effects_bottom: list[float], random_range: float) -> None:
    """The tokens a feature's decoder direction pushes up and down most, against the scale of a random direction's effects."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, tokens, effects, color, title in ((axes[0], tokens_top, effects_top, "#1e8449", "tokens it writes up"), (axes[1], tokens_bottom, effects_bottom, "#a93226", "tokens it writes down")):
        positions = range(len(tokens))
        ax.barh(positions, effects, color=color)
        ax.set_yticks(list(positions))
        ax.set_yticklabels([repr(tok) for tok in tokens], fontsize=9)
        ax.invert_yaxis()
        ax.axvline(random_range, color="k", ls=":", lw=1)
        ax.axvline(-random_range, color="k", ls=":", lw=1, label="largest effect of a random direction")
        ax.set_title(title)
        ax.set_xlabel("effect on the logit of adding 100 units of the feature")
    axes[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.show()


def plot_dose_curve(coefficients: Sequence[float], curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], perplexity: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], base_perplexity: float) -> None:
    """Target score (left) and perplexity on neutral text (right) against the steering
    coefficient, for the feature and its two controls. Each entry is (mean, low, high) over the control draws."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True)
    for ax, data, ylabel in ((axes[0], curves, "change in the target score (logit contrast)"), (axes[1], perplexity, "perplexity on neutral text")):
        for name, (mean, low, high) in data.items():
            ax.plot(coefficients, mean, "o-", color=COLORS[name], label=name, lw=2.2 if name == "feature" else 1.6)
            if name != "feature":
                ax.fill_between(coefficients, low, high, color=COLORS[name], alpha=0.2)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("steering coefficient (multiples of a unit-length direction)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_title("Does it move the target?")
    axes[1].axhline(base_perplexity, color="k", lw=0.6, ls=":")
    axes[1].set_yscale("log")
    axes[1].set_title("What does it cost? (log scale)")
    plt.tight_layout()
    plt.show()


def plot_against_feature(panels: Sequence[tuple[str, np.ndarray, str]], feature_effect: float, xlabel: str) -> None:
    """One histogram per group, `(name, values, color)`, on a shared axis, with the selected feature as a red line through all
    of them. Bars are percentages of their group, so that groups of different sizes can be compared."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 0.8 + 1.8 * len(panels)), sharex=True, sharey=True)
    everything = np.concatenate([values for _, values, _ in panels] + [[feature_effect]])
    steps = np.arange(np.floor((everything.min() - feature_effect) * 4), np.ceil((everything.max() - feature_effect) * 4) + 1.5)
    bins = feature_effect + steps / 4  # the line falls between two bars, so no bar is on both sides of it
    for ax, (name, values, color) in zip(axes, panels):
        ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)), color=COLORS[color], edgecolor="white")
        ax.axvline(0, color="k", lw=0.6)
        ax.axvline(feature_effect, color=COLORS["feature"], lw=2.5)
        ax.set_title(f"{name}: {(values > feature_effect).sum()} of {len(values)} lie right of the red line", loc="left", fontsize=10)
        ax.set_ylabel("% of them")
    axes[-1].set_xlabel(f"{xlabel} at +300 (red line: the selected feature, {feature_effect:+.2f})")
    plt.tight_layout()
    plt.show()


def plot_push_squares(panels: dict[str, t.Tensor], column: int, feature: int, limit: float = 4.0) -> None:
    """The lesson's signature figure: one square per group, on one colour scale. A row is the direction we push along, a column
    the direction whose words we score. A thin frame marks the selected feature's column in the first square."""
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 7), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.2)
    for ax, (name, square) in zip(axes, panels.items()):
        image = ax.imshow(square, cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
        ax.set_title(name, fontsize=12, pad=24)
        ax.set_xlabel("whose words we score")
        ax.set_ylabel("the direction we push along")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].add_patch(plt.Rectangle((column - 0.5, -0.5), 1, len(panels[next(iter(panels))]), fill=False, edgecolor="black", lw=1.4, clip_on=False))
    axes[0].annotate(f"feature {feature}'s words", (column, -0.8), xytext=(column + 3, -3.2), fontsize=10, va="center", annotation_clip=False, arrowprops={"arrowstyle": "->"})
    fig.colorbar(image, ax=axes, extend="both", shrink=0.85, label="change in the contrast between those words at +300")
    plt.show()


def plot_ablations(prompts_fired: Sequence[int], effects: np.ndarray, names: Sequence[int], feature_fired: int, feature_effect: float, n_prompts: int = 40) -> None:
    """What removing each feature does to the target score, against the number of prompts on which it fires at all. The
    features with a large effect carry their number."""
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.scatter(prompts_fired, effects, s=28, color=COLORS["random feature"], alpha=0.7, label=f"{len(effects)} features of the same density")
    ax.scatter([feature_fired], [feature_effect], s=90, marker="D", color=COLORS["feature"], label="the selected feature", zorder=3)
    for x, y, name in zip(prompts_fired, effects, names):
        if abs(y) > 0.1:
            ax.annotate(str(name), (x, y), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=9)
    ax.annotate(f"{sum(x == 0 for x in prompts_fired)} features never fire:\nexactly 0", (0, 0), xytext=(0, -0.2), ha="left", fontsize=9, arrowprops={"arrowstyle": "->"})
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlim(-1, n_prompts + 1)
    ax.set_xlabel(f"technical prompts on which the feature fires (of {n_prompts})")
    ax.set_ylabel("change in the target score")
    ax.set_title("Removing a feature: what can it change where it never fires?")
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.show()


def plot_shift(shift: np.ndarray, control: np.ndarray) -> None:
    """Change in firing rate of every feature between the base and chat model, next to the same measure between two halves
    of the prompts on one model."""
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(-1, 1, 81)
    ax.hist(shift, bins=bins, alpha=0.7, color=COLORS["base"], label="base vs chat, same prompts")
    ax.hist(control, bins=bins, alpha=0.7, color="#bbbbbb", label="two halves of the prompts, one model")
    ax.set_yscale("log")
    ax.set_xlabel("change in firing rate of a feature (fraction of tokens)")
    ax.set_ylabel("number of features (log scale)")
    ax.set_title("Which features change between the base and the chat model?")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(q1: dict[str, float], q2: dict[str, float], q3: dict[str, float], q4: dict[str, float], q5: dict[str, float]) -> None:
    """One panel per quiz question: the run the lesson already showed next to the changed one."""
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    panels = (
        (q1, "Q1: AUC on 40 new\nprompts per class"),
        (q2, "Q2: change in the target,\nsteering at -200"),
        (q3, "Q3: drop in the target,\nablation at 50%"),
        (q4, "Q4: AUC in the base model,\nwith and without rescaling"),
        (q5, "Q5: perplexity at +400\non neutral text"),
    )
    for ax, (values, title) in zip(axes, panels):
        ax.bar(list(values), list(values.values()), color=["#bbbbbb", "#c0392b", "#7f8c8d", "#2471a3"][: len(values)])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8, rotation=15)
    plt.tight_layout()
    plt.show()
