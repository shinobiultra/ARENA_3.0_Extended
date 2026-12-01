"""Plumbing for [5.3] Mamba from Scratch.

Nothing in here is part of the method you're learning: it is data loading, the recall prompts, a token classifier and plotting.
Every method (the scans, the block, the cache, the Δ readout, the state ablation) lives in the notebook.
"""

from __future__ import annotations

import math
import re
import string

import numpy as np
import pandas as pd
import torch as t
from huggingface_hub import hf_hub_download
from matplotlib import pyplot as plt
from torch import Tensor
from transformers import AutoTokenizer

PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
PILE_FILE = "data/train-00000-of-00001-4746b8785c874cc7.parquet"

GREEN, BLUE, ORANGE, RED, GREY = "#178f72", "#2468a2", "#db6d3a", "#bd3c45", "#8c8c8c"

CLASSES = ("digit", "content word", "function word", "punctuation", "space")
FUNCTION_WORDS = frozenset(
    "the a an of to in and or is are was were be been it that this for on with as at by from but not he she they we you i his her their its".split()
)


def load_pile_texts() -> list[str]:
    """The 10,000 documents of NeelNanda/pile-10k (a sample of the Pile), at a pinned revision."""
    path = hf_hub_download("NeelNanda/pile-10k", PILE_FILE, repo_type="dataset", revision=PILE_REVISION)
    return pd.read_parquet(path)["text"].tolist()


def load_mamba_tokenizer(model_id: str, revision: str):
    """The GPT-NeoX tokenizer that ships with the Mamba checkpoint, at its pinned revision."""
    return AutoTokenizer.from_pretrained(model_id, revision=revision)


def token_class(piece: str) -> str:
    """Which of CLASSES a decoded token belongs to: a number, a word, punctuation, or whitespace."""
    stripped = piece.strip()
    if stripped == "":
        return "space"
    if stripped.isdigit():
        return "digit"
    if all(c in string.punctuation for c in stripped):
        return "punctuation"
    if stripped.isalpha():
        return "function word" if stripped.lower() in FUNCTION_WORDS else "content word"
    return "other"


def pile_token_sample(tokenizer, texts: list[str], n_docs: int, seq_len: int, skip: int = 0) -> Tensor:
    """The first `n_docs` plain-ASCII documents of at least `seq_len` tokens, cut to `seq_len` tokens each.

    `skip` leaves out that many qualifying documents first, so that different `skip` values give disjoint samples."""
    rows = []
    for text in texts:
        if not text.isascii():
            continue
        ids = tokenizer(text)["input_ids"]
        if len(ids) < seq_len:
            continue
        if skip > 0:
            skip -= 1
            continue
        rows.append(ids[:seq_len])
        if len(rows) == n_docs:
            break
    return t.tensor(rows)


def recall_key_ids(tokenizer, limit: int = 20_000) -> list[int]:
    """Token ids of common single-token lowercase words with a leading space (' apple'), used as keys."""
    return [i for i in range(min(limit, len(tokenizer))) if re.fullmatch(r" [a-z]{4,8}", tokenizer.decode([i]))]


def digit_ids(tokenizer) -> Tensor:
    """Token ids of ' 0' ... ' 9': the ten values a key can map to."""
    return t.tensor([tokenizer.encode(f" {d}")[0] for d in range(10)])


def make_recall_prompts(tokenizer, n_prompts: int, n_before: int, n_after: int, seed: int = 0) -> tuple[Tensor, Tensor]:
    """Prompts of the form ' apple 3, river 7, stone 1, ... apple', one digit per key, ending in a key seen once before.

    Each prompt holds n_before + 1 + n_after pairs of three tokens (key, digit, comma), then the key of pair number
    `n_before` again. The answer is that pair's digit. Returns (prompts, answers): shapes (n, 3 * (n_before + 1 + n_after) + 1)
    and (n,)."""
    keys = t.tensor(recall_key_ids(tokenizer))
    digits = digit_ids(tokenizer)
    comma = tokenizer.encode(",")[0]
    n_pairs = n_before + 1 + n_after
    generator = t.Generator().manual_seed(seed)
    prompts, answers = [], []
    for _ in range(n_prompts):
        prompt_keys = keys[t.randperm(len(keys), generator=generator)[:n_pairs]]
        prompt_digits = digits[t.randint(0, 10, (n_pairs,), generator=generator)]
        pairs = t.stack([prompt_keys, prompt_digits, t.full((n_pairs,), comma)], dim=1).flatten()
        prompts.append(t.cat([pairs, prompt_keys[n_before : n_before + 1]]))
        answers.append(prompt_digits[n_before])
    return t.stack(prompts), t.stack(answers)


def binomial_halfwidth(p: float, n: int) -> float:
    """Half-width of a 95% normal-approximation interval for a proportion measured on n prompts."""
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)


def plot_class_deltas(relative: dict[str, float], null_low: float, null_high: float) -> None:
    """Relative Δ per token class, with the band that shuffled class labels give."""
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    names = list(relative)
    ax.axhspan(null_low, null_high, color=GREY, alpha=0.25, label="shuffled class labels (5th to 95th percentile)")
    ax.axhline(1.0, color=GREY, lw=1, ls="--")
    ax.bar(names, [relative[n] for n in names], color=[ORANGE if n == "space" else GREEN for n in names])
    for i, n in enumerate(names):
        ax.text(i, relative[n], f"{relative[n]:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Δ relative to the layer's average (mean over 24 layers)")
    ax.set_title("What Δ does per token in Mamba-130M: spaces get the largest step, digits the smallest")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    plt.show()


def plot_delta_heatmap(relative: Tensor, pieces: list[str], title: str) -> None:
    """Δ per token at every layer, each layer divided by its own average, for one prompt."""
    fig, ax = plt.subplots(figsize=(max(7.0, 0.42 * len(pieces)), 4.4))
    image = ax.imshow(relative.numpy(), aspect="auto", cmap="magma_r", vmin=0, vmax=max(2.0, float(relative.quantile(0.98))))
    ax.set_xticks(range(len(pieces)), [repr(p)[1:-1] for p in pieces], rotation=75, fontsize=8)
    ax.set_ylabel("layer")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Δ / the layer's average")
    fig.tight_layout()
    plt.show()


def plot_signature(analytic, recall: dict, chance: float, n_prompts: int) -> plt.Figure:
    """The lesson's result in two panels: the analytic organism (left) and the real Mamba-130M (right)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)
    distances = analytic.distances.tolist()
    left.plot(distances, analytic.selective_error, "o-", lw=2.5, color=GREEN, label="selective state")
    left.plot(distances, analytic.attention_error, "s-", lw=2.0, color=BLUE, label="causal attention")
    left.plot(distances, analytic.convolution_error, "^-", lw=2.0, color=ORANGE, label=f"causal conv, K={analytic.conv_kernel}")
    left.axvline(analytic.conv_kernel, color="#555555", ls="--", lw=1, label="conv horizon")
    left.set_xscale("log", base=2)
    left.set_xticks(distances, [str(d) for d in distances], fontsize=8)
    left.set_xlabel("WRITE-to-READ distance (tokens)")
    left.set_ylabel("mean absolute error of the read")
    left.set_title(f"A. The analytic organism: the selective state holds a value across {max(distances)} tokens")
    left.legend(frameon=False, fontsize=8)
    left.grid(alpha=0.2)

    d = recall["distances"]
    styles = {
        "intact": (GREEN, "o-", "intact Mamba-130M"),
        "after": (RED, "s-", "state erased right after the pair"),
        "before": (BLUE, "^-", "state erased before the pair"),
        "reset": (ORANGE, "v-", "state erased before every token (convolution only)"),
    }
    for key, (colour, marker, label) in styles.items():
        values = np.array(recall[key])
        err = [binomial_halfwidth(p, n_prompts) for p in values]
        right.errorbar(d, values, yerr=err, fmt=marker, color=colour, lw=2, capsize=3, label=label)
    right.axhline(chance, color="#222222", ls="--", lw=1, label=f"chance ({chance:.0%})")
    right.axvline(73, color="#555555", ls=":", lw=1, label="stacked convolution reach (73 tokens)")
    right.set_xscale("log", base=2)
    right.set_xticks(d, [str(x) for x in d], fontsize=8)
    right.set_ylim(0, max(0.7, float(np.max(recall["intact"])) + 0.1))
    right.set_xlabel("distance from the pair to the question (tokens)")
    right.set_ylabel("recall: the digit is the top-ranked digit")
    right.set_title("B. The real Mamba-130M recalls a digit, and erasing its state removes the recall")
    right.legend(frameon=False, fontsize=8, loc="upper right")
    right.grid(alpha=0.2)
    plt.show()
    return fig


def plot_quiz_runs(panels: list[dict]) -> None:
    """
    One figure with every key run of the quiz, one bar panel per question. Each panel is a dict with `title`, `ylabel`,
    `bars` (label -> value), optional `highlight` (labels drawn in orange, the quiz's changed runs), `ylim` and `fmt`.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.4))
    for ax, panel in zip(np.atleast_1d(axes), panels):
        labels, values = list(panel["bars"]), list(panel["bars"].values())
        colours = [ORANGE if label in panel.get("highlight", ()) else GREY for label in labels]
        ax.bar(range(len(values)), values, color=colours)
        for i, v in enumerate(values):
            ax.text(i, v, panel.get("fmt", "{:.2f}").format(v), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(panel["ylabel"], fontsize=8)
        ax.set_title(panel["title"], fontsize=9)
        if "ylim" in panel:
            ax.set_ylim(*panel["ylim"])
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Every key run of the quiz (orange: the run the question changes; grey: runs from the lesson)", fontsize=10)
    plt.tight_layout()
    plt.show()


def plot_memory_errors(result, title_prefix: str = "", ax=None) -> None:
    """Read error against WRITE-to-READ distance for the selective state, attention and a causal convolution."""
    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
    distances = result.distances.tolist()
    ax.plot(distances, result.selective_error, "o-", lw=2.5, color=GREEN, label="selective state")
    ax.plot(distances, result.attention_error, "s-", lw=2.2, color=BLUE, label="causal attention")
    ax.plot(distances, result.convolution_error, "^-", lw=2.2, color=ORANGE, label=f"causal conv, K={result.conv_kernel}")
    ax.axvline(result.conv_kernel, color="#555555", ls="--", lw=1, label="conv horizon")
    ax.set_xscale("log", base=2)
    ax.set_xticks(distances, [str(x) for x in distances])
    ax.set_title(f"{title_prefix}Read error as the WRITE moves farther away")
    ax.set_xlabel("WRITE-to-READ distance (tokens)")
    ax.set_ylabel("mean absolute error")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    if own_figure:
        fig.tight_layout()
        plt.show()


def plot_memory_organism(result, reads: dict[str, float], target: float) -> None:
    """The organism in three panels: the state across a long hold, the error against distance, and the reads at the longest distance."""
    fig = plt.figure(figsize=(13, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(1.05, 1))
    ax_state, ax_error, ax_reads = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    n = result.trace_state.numel()
    ax_state.step(np.arange(-1, n), np.concatenate([[0.0], result.trace_state.numpy()]), where="post", lw=2.8, color=GREEN)
    ax_state.scatter([0, n - 1], result.trace_state[[0, -1]].numpy(), s=65, color=[ORANGE, BLUE], zorder=3)
    ax_state.axvspan(-0.4, 0.4, color=ORANGE, alpha=0.12)
    ax_state.axvspan(n - 1.4, n - 0.6, color=BLUE, alpha=0.12)
    ax_state.set_title(f"A. The selective state holds the written value across {n - 1} tokens (WRITE, holds, READ)")
    ax_state.set_ylabel("state value")
    ax_state.set_xlabel("token position")
    ax_state.set_ylim(-0.08 * target, 1.15 * target)
    ax_state.grid(axis="y", alpha=0.2)
    plot_memory_errors(result, ax=ax_error)
    ax_error.set_title("B. Read error as the WRITE moves farther away")
    colours = [GREEN, RED, BLUE, ORANGE]
    ax_reads.bar(list(reads), list(reads.values()), color=colours[: len(reads)])
    ax_reads.axhline(target, color="#222222", ls="--", lw=1, label="target")
    ax_reads.set_title(f"C. The read at distance {n - 1}, and the same read after erasing the state")
    ax_reads.set_ylabel("read value")
    ax_reads.tick_params(axis="x", rotation=18)
    ax_reads.legend(frameon=False)
    ax_reads.grid(axis="y", alpha=0.2)
    plt.show()
