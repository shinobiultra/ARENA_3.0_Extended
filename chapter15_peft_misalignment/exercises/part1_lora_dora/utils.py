"""Plumbing for [15.1] LoRA and DoRA from Scratch: the review-sentiment task, model loading, accuracy and plots.

The methods the lesson teaches (LoRA, DoRA, the training loop, the spectrum and intruder measurements) are written by
you in the notebook. This module only builds the task, loads the model and draws the figures.
"""

from __future__ import annotations

import itertools
import random
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "EleutherAI/gpt-neo-125m"
REVISION = "21def0189f5705e2521767faed922f1f15e7d7db"
TARGETS = ("q_proj", "v_proj")  # attention query and value projections: the classic LoRA sites
MLP_TARGETS = ("c_fc", "c_proj")
N_LAYERS = 12

# The task: read a short review and say " positive" or " negative". Half of the reviews negate their adjective
# ("not boring"), so the base model's word-level habit is wrong on them and fine-tuning has something to learn.
ITEMS = ("film", "book", "game", "show", "meal", "hotel", "album", "play")
TRAIN_ADJECTIVES = (
    ("awful", "wonderful"), ("terrible", "excellent"), ("dreadful", "delightful"), ("horrible", "fantastic"),
    ("boring", "enjoyable"), ("disappointing", "brilliant"), ("unpleasant", "impressive"), ("poor", "amazing"),
)
OOD_ADJECTIVES = (("lousy", "superb"), ("abysmal", "marvelous"), ("tedious", "outstanding"), ("inferior", "satisfying"))
TRAIN_FRAMES = (
    "I thought the {item} was {adj}.", "After trying the {item}, I found it {adj}.", "In my opinion, this {item} is {adj}.",
    "The {item} left me with one impression: {adj}.", "Honestly, the {item} was {adj}.",
    "We tried the {item} last week and it was {adj}.",
)
OOD_FRAMES = (
    "My verdict on this {item}: {adj}.", "Having finished the {item}, I can say it was {adj}.",
    "Looking back on the {item}, the word I would choose is {adj}.", "This is my personal assessment of the {item}: {adj}.",
)
TRAIN_NEGATORS = ("", "not ", "never ")
OOD_NEGATORS = ("", "hardly ", "by no means ")


def _reviews(frames, adjectives, items, negators) -> list[tuple[str, int]]:
    rows = []
    for frame, item, pair, label, negator in itertools.product(frames, items, adjectives, (0, 1), negators):
        text = frame.format(item=item, adj=negator + pair[label])
        rows.append((f"Review: {text}\nSentiment:", label ^ int(negator != "")))  # a negated adjective flips the label
    return rows


def make_rows(seed: int = 0) -> SimpleNamespace:
    """The three splits as (prompt, label) rows: train, test (unseen reviews, same wording) and ood.

    `ood` uses frames, adjectives, items and negators the model never trains on.
    """
    pool = _reviews(TRAIN_FRAMES, TRAIN_ADJECTIVES, ITEMS[:6], TRAIN_NEGATORS)
    random.Random(seed).shuffle(pool)
    cut = int(0.75 * len(pool))
    return SimpleNamespace(train=pool[:cut], test=pool[cut:], ood=_reviews(OOD_FRAMES, OOD_ADJECTIVES, ITEMS, OOD_NEGATORS))


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # the answer position is the last one in every row
    return tokenizer


def load_base_model(device: str | t.device) -> t.nn.Module:
    """GPT-Neo-125M in float32, pinned to a revision."""
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, dtype=t.float32).to(device)


def encode(rows: list[tuple[str, int]], tokenizer, device: str | t.device) -> dict:
    """Tokenise rows into the tensors `train_adapter` and `accuracy` use (left-padded, with position ids)."""
    encoded = tokenizer([text for text, _ in rows], return_tensors="pt", padding=True)
    mask = encoded.attention_mask
    negative, positive = (tokenizer.encode(word)[0] for word in (" negative", " positive"))
    labels = t.tensor([positive if label else negative for _, label in rows])
    return {
        "input_ids": encoded.input_ids.to(device),
        "attention_mask": mask.to(device),
        "position_ids": (mask.cumsum(-1) - 1).clamp(min=0).to(device),  # real tokens count from 0 whatever the padding
        "labels": labels.to(device),
        "y": t.tensor([label for _, label in rows]).to(device),
        "answer_ids": (negative, positive),
    }


def shuffled_labels(data: dict, seed: int = 123) -> dict:
    """A copy of `data` whose training labels are permuted: the same prompts with no signal."""
    order = t.randperm(len(data["labels"]), generator=t.Generator().manual_seed(seed)).to(data["labels"].device)
    return {**data, "labels": data["labels"][order]}


@t.no_grad()
def accuracy(model: t.nn.Module, data: dict, batch_size: int = 128) -> float:
    """Share of prompts where the logit of " positive" beats the logit of " negative" at the answer position."""
    was_training = model.training
    model.eval()
    negative, positive = data["answer_ids"]
    correct = 0
    for start in range(0, len(data["y"]), batch_size):
        part = slice(start, start + batch_size)
        logits = model(
            input_ids=data["input_ids"][part], attention_mask=data["attention_mask"][part], position_ids=data["position_ids"][part]
        ).logits[:, -1]
        correct += ((logits[:, positive] > logits[:, negative]).long() == data["y"][part]).sum().item()
    model.train(was_training)
    return correct / len(data["y"])


def attention_weight(model: t.nn.Module, layer: int, which: str) -> t.Tensor:
    """The effective `q` or `v` weight of one layer (adapter merged in if there is one), as float32 on the CPU."""
    module = getattr(model.transformer.h[layer].attn.attention, f"{which}_proj")
    weight = module.merged_weight() if hasattr(module, "merged_weight") else module.weight
    return weight.detach().float().cpu()


def attention_weights(model: t.nn.Module) -> dict[tuple[int, str], t.Tensor]:
    """The 24 attention weights we examine: query and value in each of the 12 layers."""
    return {(layer, which): attention_weight(model, layer, which) for layer in range(N_LAYERS) for which in ("q", "v")}


@t.no_grad()
def set_attention_weights(model: t.nn.Module, weights: dict[tuple[int, str], t.Tensor]) -> None:
    """Overwrite the 24 attention weights of a plain model (used to test the same-norm random control)."""
    for (layer, which), weight in weights.items():
        target = getattr(model.transformer.h[layer].attn.attention, f"{which}_proj").weight
        target.copy_(weight.to(target))


# --- Plots -------------------------------------------------------------------------------------------------------

COLORS = {
    "LoRA r=1": "#9ec1d9", "LoRA r=4": "#37688c", "LoRA r=16": "#1c3a57", "DoRA r=4": "#b64e32", "full fine-tuning": "#438579",
    "same-norm random": "#a38871", "random labels": "#707c86",
}


def plot_dm_dd(points: dict[str, np.ndarray]) -> None:
    """Magnitude change against direction change at every checkpoint, layer and weight, one panel per method."""
    fig, axes = plt.subplots(1, len(points), figsize=(4.2 * len(points), 3.8), constrained_layout=True, sharey=False)
    for ax, (name, xy) in zip(np.atleast_1d(axes), points.items()):
        ax.scatter(xy[:, 1], xy[:, 0], s=10, alpha=0.5, color=COLORS[name])
        corr = np.corrcoef(xy[:, 1], xy[:, 0])[0, 1]
        ax.set(title=f"{name}: correlation {corr:+.2f}", xlabel="direction change  (1 − cosine, mean over output units)")
    np.atleast_1d(axes)[0].set_ylabel("magnitude change  (mean |Δ row norm|)")
    plt.show()


def plot_spectra(spectra: dict[str, np.ndarray], layer: int) -> None:
    """Singular values of the update in one layer's v_proj for each method, on a log axis."""
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    for name, values in spectra.items():
        ax.plot(np.arange(1, len(values) + 1), values, marker="o", ms=3, label=name, color=COLORS[name])
    ax.set(yscale="log", xscale="log", xlabel="singular value index", ylabel="singular value of ΔW",
           title=f"What each method added to layer {layer}'s v_proj")
    ax.legend(fontsize=8)
    plt.show()


def plot_signature(rows: list[dict], per_layer: dict[str, np.ndarray], eff_rank: dict[str, np.ndarray], zero_shot: float) -> None:
    """The signature figure: held-out accuracy, intruder dimensions and effective rank for every method and control."""
    names = [row["name"] for row in rows]
    fig = plt.figure(figsize=(17, 8.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(grid[0, 0])
    acc = [row["ood"] for row in rows]
    ax.bar(range(len(names)), acc, color=[COLORS[n] for n in names])
    for i, row in enumerate(rows):
        ax.vlines(i, min(row["ood_seeds"]), max(row["ood_seeds"]), color="black", lw=1.2)
    ax.axhline(0.5, ls=":", color="gray", lw=1, label="chance")
    ax.axhline(zero_shot, ls="--", color="black", lw=1, label="before any training")
    ax.legend(fontsize=8, loc="lower left")
    ax.set(ylim=(0.4, 1.02), ylabel="held-out accuracy (mean and range of 3 seeds)", title="What each method can do")
    ax2 = fig.add_subplot(grid[0, 1])
    ax2.bar(range(len(names)), [np.mean(row["intruder_seeds"]) for row in rows], color=[COLORS[n] for n in names])
    for i, row in enumerate(rows):
        ax2.vlines(i, min(row["intruder_seeds"]), max(row["intruder_seeds"]), color="black", lw=1.2)
    ax2.set(ylabel="intruder dimensions (mean, range of 3 seeds)", title="What it adds to the pretrained weights")
    ax3 = fig.add_subplot(grid[0, 2])
    ax3.bar(range(len(names)), [row["eff_rank"] for row in rows], color=[COLORS[n] for n in names])
    ax3.set(ylabel="effective rank of ΔW (mean over 24)", title="How many directions it writes")
    for a in (ax, ax2, ax3):
        a.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8)
    ax4 = fig.add_subplot(grid[1, 0:2])
    for name, counts in per_layer.items():
        ax4.plot(range(N_LAYERS), counts, marker="o", ms=4, label=name, color=COLORS[name])
    ax4.set(xlabel="layer", ylabel="intruder dimensions (q_proj + v_proj)", title="Where the intruders are (seed 0)")
    ax4.legend(fontsize=7, ncol=2)
    ax5 = fig.add_subplot(grid[1, 2])
    for name, values in eff_rank.items():
        ax5.plot(range(N_LAYERS), values, marker="o", ms=4, label=name, color=COLORS[name])
    ax5.set(xlabel="layer", ylabel="effective rank of ΔW (q + v mean)", yscale="log", title="Effective rank by layer")
    plt.show()


def plot_quiz_runs(q1: dict, q2: dict, q3: dict, q4: dict, q5: dict) -> None:
    """One panel per quiz question: the runs that make the key."""
    fig, axes = plt.subplots(1, 5, figsize=(21, 4), constrained_layout=True)
    for ax, values, title, ylabel in [
        (axes[0], q1, "Q1: rank", "held-out accuracy"),
        (axes[1], q2, "Q2: alpha at rank 16", "held-out accuracy"),
        (axes[3], q4, "Q4: trainable weights", "weights"),
        (axes[4], q5, "Q5: overlap of top-4 directions", "overlap"),
    ]:
        ax.bar(range(len(values)), list(values.values()), color="#37688c")
        ax.set_xticks(range(len(values)), list(values.keys()), rotation=20, ha="right", fontsize=8)
        ax.set(title=title, ylabel=ylabel)
    for ax in (axes[0], axes[1]):
        ax.set_ylim(0.4, 1.02)
    width = 0.38
    for offset, (label, counts) in enumerate(q3.items()):
        axes[2].bar(np.arange(3) + (offset - 0.5) * width, counts, width, label=label)
    axes[2].set_xticks(range(3), ["rank 1", "rank 4", "rank 16"])
    axes[2].set(title="Q3: intruder dimensions", ylabel="count over 24 weights")
    axes[2].legend(fontsize=8)
    plt.show()
