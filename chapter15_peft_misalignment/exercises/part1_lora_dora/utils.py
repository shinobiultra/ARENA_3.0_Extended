"""Plumbing for [15.1] LoRA and DoRA from Scratch: the review pairs, model loading, scoring and figures.

The methods the lesson teaches (LoRA, DoRA, training, taking a change apart, reading an adapter) are written by you in
the notebook. This module builds the reviews, loads the model, swaps weights in and out, and draws the figures.
"""

from __future__ import annotations

import copy
import itertools
import random
import re
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

transformers.logging.set_verbosity_error()  # no load reports or tokenizer notices between the results
MODEL_ID = "EleutherAI/gpt-neo-125m"
REVISION = "21def0189f5705e2521767faed922f1f15e7d7db"
N_LAYERS = 12
ATTENTION = ("q_proj", "k_proj", "v_proj", "out_proj")
MATRICES = ATTENTION + ("c_fc", "c_proj")  # the six weight matrices of a block: four in attention, two in the MLP

# --- The reviews ---------------------------------------------------------------------------------------------------
# A review has two clauses. One holds the adjective, and {s} is the word just before it. {o} is a word in the other
# clause. Every pair fills the two places with the same two words, once in each order.

NEGATORS, PLAIN = ("not", "never"), ("now", "truly")
NEW_NEGATORS = ("hardly", "scarcely", "no longer", "by no means", "in no way")
NEW_PLAIN = ("certainly", "definitely", "once more", "by all means", "in every way")
KEPT_NEGATORS = ("barely", "rarely", "seldom", "nowhere near", "anything but")
KEPT_PLAIN = ("clearly", "utterly", "extremely", "really very", "nothing but")

ITEMS = ("film", "book", "game", "show", "meal", "hotel")
NEW_ITEMS, KEPT_ITEMS = ("album", "play", "song"), ("novel", "concert", "lecture")
ADJECTIVES = (
    ("awful", "wonderful"), ("terrible", "excellent"), ("dreadful", "delightful"), ("horrible", "fantastic"),
    ("boring", "enjoyable"), ("disappointing", "brilliant"), ("unpleasant", "impressive"), ("poor", "amazing"),
)
NEW_ADJECTIVES = (("lousy", "superb"), ("tedious", "outstanding"), ("bad", "good"), ("dull", "charming"))
KEPT_ADJECTIVES = (("abysmal", "marvelous"), ("inferior", "satisfying"), ("ugly", "lovely"), ("mediocre", "splendid"))
FRAMES = (
    "I had {o} heard of this {item}, and it was {s} {adj}.",
    "We had {o} planned to try the {item}. I found it {s} {adj} overall.",
    "Last week my friends had {o} mentioned the {item}, which was {s} {adj} for me.",
    "The {item} we chose was {s} {adj}, which I had {o} expected.",
    "It was {s} {adj}, this {item} that my family had {o} known about.",
    "For me the {item} was {s} {adj}, and my friends had {o} heard of it.",
)
NEW_FRAMES = (
    "Having {o} read about the {item}, I can say it was {s} {adj}.",
    "The critics had {o} discussed this {item}; to me it seemed {s} {adj}.",
    "Looking back, the {item} was {s} {adj}, though my friends at home had {o} thought about it.",
    "My verdict: this {item} is {s} {adj}. The critics in town had {o} discussed it.",
)
KEPT_FRAMES = (
    "They had {o} told us about the {item}, but it turned out {s} {adj}.",
    "All in all, the {item} felt {s} {adj}, and my neighbours had {o} told us about it.",
)


def make_review(frame: str, item: str, adjective: str, good: int, before: str, other: str, negated: bool) -> dict:
    """One prompt, its label (1 = positive), and the character spans of the two words and the adjective."""
    text, spans = "Review: ", {}
    for piece in re.split(r"(\{\w+\})", frame):
        value = {"{o}": other, "{s}": before, "{item}": item, "{adj}": adjective}.get(piece, piece)
        if piece in ("{o}", "{s}", "{adj}"):
            spans[piece] = (len(text), len(text) + len(value))
        text += value
    return {
        "text": text + "\nSentiment:", "y": good ^ int(negated), "negated": negated,
        "negator": spans["{s}"] if negated else spans["{o}"], "adjective": spans["{adj}"],
    }


def make_pairs(frames, items, adjectives, word_pairs) -> list[dict]:
    """Reviews in pairs: rows 2i and 2i + 1 hold the same words, and only the first of the two is negated."""
    rows = []
    for frame, item, pair, good, (negator, plain) in itertools.product(frames, items, adjectives, (0, 1), word_pairs):
        rows.append(make_review(frame, item, pair[good], good, negator, plain, True))
        rows.append(make_review(frame, item, pair[good], good, plain, negator, False))
    return rows


def make_splits(seed: int = 0) -> dict[str, list[dict]]:
    """The reviews to train on, and three sets of new ones.

    train       sentences, things and adjectives for training, with not/never and now/truly
    new         sentences, things and adjectives that training never sees, same four words
    new words   the new sentences, with five negators that training never sees either
    kept aside  other sentences and other words again, for one last check
    """
    stems = list(itertools.product(FRAMES, ITEMS, ADJECTIVES))
    random.Random(seed).shuffle(stems)
    known = list(itertools.product(NEGATORS, PLAIN))
    return {
        "train": [row for f, i, a in stems[: int(0.75 * len(stems))] for row in make_pairs((f,), (i,), (a,), known)],
        "new": make_pairs(NEW_FRAMES, NEW_ITEMS, NEW_ADJECTIVES, known),
        "new words": make_pairs(NEW_FRAMES, NEW_ITEMS, NEW_ADJECTIVES, list(zip(NEW_NEGATORS, NEW_PLAIN))),
        "kept aside": make_pairs(KEPT_FRAMES, KEPT_ITEMS, KEPT_ADJECTIVES, list(zip(KEPT_NEGATORS, KEPT_PLAIN))),
    }


def double_negations() -> list[dict]:
    """New reviews with "never not" before the adjective, so that the adjective's own meaning is back."""
    rows = []
    for frame, item, pair, good in itertools.product(NEW_FRAMES, NEW_ITEMS, NEW_ADJECTIVES, (0, 1)):
        rows.append(make_review(frame, item, pair[good], good, "never not", "already", False))
    return rows


# --- Model and data ------------------------------------------------------------------------------------------------


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # the answer position is the last one in every row
    return tokenizer


def load_base_model(device: str | t.device) -> t.nn.Module:
    """GPT-Neo-125M in float32 at a fixed revision, frozen."""
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.float32)
    return model.to(device).eval().requires_grad_(False)


def light_copy(model: t.nn.Module) -> t.nn.Module:
    """A copy with modules of its own that shares the frozen weights, so that swapping one layer leaves `model` alone."""
    return copy.deepcopy(model, {id(tensor): tensor for tensor in itertools.chain(model.parameters(), model.buffers())})


def encode(rows: list[dict], tokenizer, device: str | t.device) -> dict:
    """Tokenise reviews (padded on the left).

    Besides the model's inputs this holds `y` (1 = positive), `labels` (the id of the right answer word), and the
    (batch, seq) masks `real` (not padding), `negator` and `adjective`.
    """
    batch = tokenizer([row["text"] for row in rows], return_tensors="pt", padding=True, return_offsets_mapping=True)
    mask, starts, ends = batch.attention_mask, batch.offset_mapping[..., 0], batch.offset_mapping[..., 1]

    def tokens_of(key: str) -> t.Tensor:
        span = t.tensor([row[key] for row in rows])
        return (starts < span[:, 1:]) & (ends > span[:, :1]) & mask.bool()

    negative, positive = (tokenizer.encode(word)[0] for word in (" negative", " positive"))
    y = t.tensor([row["y"] for row in rows])
    data = {
        "input_ids": batch.input_ids, "attention_mask": mask,
        "position_ids": (mask.cumsum(-1) - 1).clamp(min=0),  # real tokens count from 0 whatever the padding
        "y": y, "labels": t.where(y.bool(), positive, negative), "negated": t.tensor([row["negated"] for row in rows]),
        "real": mask.bool(), "negator": tokens_of("negator"), "adjective": tokens_of("adjective"),
    }
    data = {key: value.to(device) for key, value in data.items()}
    data["answer_ids"] = (negative, positive)
    data["tokens"] = [[tokenizer.decode(int(i)) for i, m in zip(ids, ms) if m] for ids, ms in zip(batch.input_ids, mask)]
    return data


def shuffled_labels(data: dict, seed: int = 0) -> dict:
    """The same prompts with the right answers dealt out at random: nothing about negation is left to learn."""
    order = t.randperm(len(data["labels"]), generator=t.Generator().manual_seed(1000 + seed)).to(data["labels"].device)
    return {**data, "labels": data["labels"][order]}


@t.no_grad()
def margins(model: t.nn.Module, data: dict, batch_size: int = 256) -> t.Tensor:
    """Logit of " positive" minus logit of " negative" after "Sentiment:", one number per review."""
    negative, positive = data["answer_ids"]
    difference = model.lm_head.weight[positive] - model.lm_head.weight[negative]
    out = []
    for start in range(0, len(data["y"]), batch_size):
        inputs = {key: data[key][start : start + batch_size] for key in ("input_ids", "attention_mask", "position_ids")}
        out.append(model.transformer(**inputs).last_hidden_state[:, -1] @ difference)
    return t.cat(out)


# --- Weights in and out --------------------------------------------------------------------------------------------


def home(model: t.nn.Module, layer: int, name: str) -> t.nn.Module:
    """The module that holds matrix `name` of a block: its attention or its MLP."""
    block = model.transformer.h[layer]
    return block.attn.attention if name in ATTENTION else block.mlp


def get_weights(model: t.nn.Module, layers=range(N_LAYERS), names=MATRICES) -> dict[tuple[int, str], t.Tensor]:
    """{(layer, name): weight} for the block matrices, with any adapter merged in."""
    out = {}
    for layer, name in itertools.product(layers, names):
        module = getattr(home(model, layer, name), name)
        weight = module.merged_weight() if hasattr(module, "merged_weight") else module.weight
        out[layer, name] = weight.detach().clone()
    return out


@t.no_grad()
def set_weights(model: t.nn.Module, weights: dict[tuple[int, str], t.Tensor]) -> t.nn.Module:
    """Overwrite block matrices of a plain model (no adapters), in place."""
    for (layer, name), weight in weights.items():
        getattr(home(model, layer, name), name).weight.copy_(weight)
    return model


def pretrained_except(model: t.nn.Module, base_model: t.nn.Module) -> t.nn.Module:
    """A copy of `model` whose 72 block matrices are the pretrained ones: only embeddings, norms and biases differ."""
    return set_weights(copy.deepcopy(model), get_weights(base_model))


# --- Figures -------------------------------------------------------------------------------------------------------

BLUE, RED, GREEN, GRAY, SAND = "#2f6690", "#c0492f", "#3d8168", "#6b7780", "#b08a5b"


def plot_scores(scores: dict[str, list[float]], frozen: float, title: str, controls: tuple[str, ...] = ()) -> None:
    """One row per run, one dot per seed; controls in grey."""
    fig, ax = plt.subplots(figsize=(8.5, 0.52 * len(scores) + 1.5), constrained_layout=True)
    for row, (name, values) in enumerate(scores.items()):
        color = GRAY if name in controls else BLUE
        ax.plot([0, np.mean(values)], [row, row], color=color, lw=5, alpha=0.25, solid_capstyle="butt")
        ax.scatter(values, [row] * len(values), color=color, s=42, zorder=3)
    ax.axvline(frozen, color="black", ls="--", lw=1.2, label="before any training")
    ax.axvline(0.25, color="black", ls=":", lw=1.2, label="coin flips")
    ax.set_yticks(range(len(scores)), list(scores))
    ax.set(xlim=(0, 1.02), ylim=(len(scores) - 0.4, -0.6), xlabel="share of pairs with both reviews right (one dot per training seed)", title=title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32 if len(scores) < 5 else -0.2), ncol=2, frameon=False)
    ax.grid(axis="y", visible=False)
    plt.show()


def plot_sweep(sweep: dict[str, dict[float, list[float]]], whole: dict[str, list[float]], frozen: float) -> None:
    """Score against learning rate, one dot per seed: a line for each half of DoRA, and DoRA and LoRA at the left."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    left = min(min(runs) for runs in sweep.values())
    for (name, runs), color in zip(sweep.items(), (RED, BLUE, SAND)):
        rates = sorted(runs)
        place = rates if len(rates) > 1 else [1.14 * lr for lr in rates]  # a single rate sits beside the lines
        ax.plot(place, [np.mean(runs[lr]) for lr in rates], color=color, lw=2.8, marker="_", ms=16, label=name)
        for x, lr in zip(place, rates):
            ax.scatter([x] * len(runs[lr]), runs[lr], color=color, s=36, zorder=3)
    for (name, values), color, shift in zip(whole.items(), (GREEN, GRAY), (0.62, 0.75)):
        ax.scatter([left * shift] * len(values), values, color=color, marker="D", s=30, zorder=3, label=f"{name}, at {left:g}")
    ax.axhline(frozen, color="black", ls="--", lw=1.2, label="before any training")
    ax.axhline(0.25, color="black", ls=":", lw=1.2, label="coin flips")
    ax.set_xscale("log")
    ticks = sorted({lr for runs in sweep.values() for lr in runs})
    ax.set_xticks(ticks, [f"{lr:g}" for lr in ticks])
    ax.minorticks_off()
    ax.set(ylim=(-0.02, 1.02), xlabel="learning rate", ylabel="share of pairs with both reviews right", title="Half of DoRA at three learning rates")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=9)
    plt.show()


CURVES = {
    "change": ("k directions of the change", BLUE, "-"),
    "pretrained": ("k directions of the pretrained weights (+ the whole change)", RED, "-"),
    "random directions": ("control: same sizes, random directions", GRAY, "--"),
    "random pick": ("control: k directions of the change, picked at random", SAND, "--"),
}


def plot_truncation(
    curves: list[dict[str, dict[int, float]]], frozen: float, guesses: dict[str, dict[int, float]] | None = None
) -> None:
    """The truncation figure: k on a log axis (0 at the left edge), one thin line per seed and their mean."""
    fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
    place = lambda ks: [0.5 if k == 0 else k for k in ks]
    for name, (label, color, style) in CURVES.items():
        ks = sorted(curves[0][name])
        values = np.array([[curve[name][k] for k in ks] for curve in curves])
        for line in values:
            ax.plot(place(ks), line, color=color, ls=style, lw=0.9, alpha=0.45)
        ax.plot(place(ks), values.mean(0), color=color, ls=style, lw=2.8, marker="o", ms=5, label=label)
    for name, guess in (guesses or {}).items():
        if guess:
            ax.plot(place(sorted(guess)), [guess[k] for k in sorted(guess)], color=CURVES[name][1], ls=":", lw=2, marker="x", label=f"your guess: {name}")
    ax.axhline(frozen, color="black", ls="--", lw=1.2)
    ax.text(700, frozen + 0.012, "before any training", ha="right", va="bottom", fontsize=9)
    ticks = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768]
    ax.set_xscale("log", base=2)
    ax.set_xticks(place(ticks), [str(k) for k in ticks])
    ax.minorticks_off()
    ax.set(ylim=(-0.02, 1.02), xlabel="k = directions kept in each of the 72 matrices (of 768)", ylabel="share of pairs with both reviews right",
           title="How much of each matrix does the task need?")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=9)
    plt.show()


def plot_reads(panels: dict[str, t.Tensor], data: dict, rows: tuple[int, ...], marked: str = "negator") -> None:
    """Every token of a few reviews on a coloured tile: how strongly each panel's direction reads it.

    `panels` maps a title to (batch, seq) reads. Colours are scaled per panel; the marked word gets a black frame.
    """
    fig, axes = plt.subplots(len(panels), 1, figsize=(15, (0.52 * len(rows) + 0.75) * len(panels)), constrained_layout=True, squeeze=False)
    right = 0.0
    for ax, (title, reads) in zip(axes[:, 0], panels.items()):
        reads = reads.detach().float().cpu()
        top = float(reads[list(rows)][data["real"][list(rows)].cpu()].abs().max())
        for line, row in enumerate(rows):
            real = data["real"][row].cpu()
            values, frame, x = reads[row][real], data[marked][row].cpu()[real], 0.0
            for token, value, framed in zip(data["tokens"][row], values.tolist(), frame.tolist()):
                shown = token.replace("\n", "\\n").strip()
                width = 0.0098 * max(len(shown), 1) + 0.008
                shade = plt.cm.RdBu_r(0.5 + 0.5 * value / top)
                ax.add_patch(plt.Rectangle((x, line - 0.4), width, 0.8, facecolor=shade, edgecolor="black" if framed else "white", lw=2 if framed else 0.6, zorder=3 if framed else 2))
                ax.text(x + width / 2, line, shown, ha="center", va="center", fontsize=9, color="white" if abs(value) > 0.62 * top else "black", zorder=4)
                x += width + 0.0015
            ax.text(x + 0.008, line, ["negative", "positive"][int(data["y"][row])], va="center", fontsize=9, style="italic", color=GRAY)
            right = max(right, x + 0.07)
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_title(title, loc="left", fontsize=11)
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_xlim(0, right)
    plt.show()


def plot_quiz_runs(panels: list[SimpleNamespace]) -> None:
    """One panel per quiz question: every seed as a dot, with the interval edges as lines."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels), 3.9), constrained_layout=True)
    for ax, panel in zip(np.atleast_1d(axes), panels):
        for i, (name, values) in enumerate(panel.values.items()):
            ax.scatter([i] * len(values), values, color=BLUE, s=36, zorder=3)
        for edge in panel.edges:
            ax.axhline(edge, color=GRAY, lw=0.9, ls=":")
        ax.set_xticks(range(len(panel.values)), list(panel.values), fontsize=8)
        ax.set(title=panel.title, ylabel=panel.ylabel, xlim=(-0.6, len(panel.values) - 0.4), ylim=(-0.02, 1.02))
        ax.grid(visible=False)  # the only lines are the edges between the answers
    plt.show()
