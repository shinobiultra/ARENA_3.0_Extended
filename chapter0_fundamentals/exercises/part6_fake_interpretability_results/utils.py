"""Plumbing for [0.6] How to Know When an Interpretability Result Is Fake.

Nothing in here is part of the method you're learning: it's data loading, a probe that is only there to compare
capacities, and plotting. Every audit (the split, the probe, the selection, the nulls, the patch) lives in the notebook.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from matplotlib import pyplot as plt
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
PILE_FILE = "data/train-00000-of-00001-4746b8785c874cc7.parquet"

BLUE, ORANGE, GREY, GREEN, RED = "#3b6ea8", "#d9822b", "#8c8c8c", "#4c9a5f", "#b8433f"
CODE_CHARACTERS = set("{}[]<>=;\\/_|#$")


def load_gpt2(device: t.device):
    """GPT-2 Small in TransformerLens, from pinned Hugging Face weights. Gradients are off: we never train it."""
    from transformer_lens import HookedTransformer

    hf_model = AutoModelForCausalLM.from_pretrained("gpt2", revision=GPT2_REVISION)
    hf_tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)
    model = HookedTransformer.from_pretrained("gpt2-small", hf_model=hf_model, tokenizer=hf_tokenizer, device=device)
    return model.requires_grad_(False)


def load_pile_texts() -> list[str]:
    """The 10,000 documents of NeelNanda/pile-10k (a sample of the Pile), at a pinned revision."""
    path = hf_hub_download("NeelNanda/pile-10k", PILE_FILE, repo_type="dataset", revision=PILE_REVISION)
    return pd.read_parquet(path)["text"].tolist()


def token_tables(model, device: t.device) -> tuple[Tensor, Tensor]:
    """Two boolean tables over the whole vocabulary: is this token a straight quotation mark (with or without a
    leading space), and does it start with a capital letter (ignoring a leading space)?"""
    pieces = [model.tokenizer.decode([i]) for i in range(model.cfg.d_vocab)]
    is_quote = t.tensor([p.strip() == '"' for p in pieces], device=device)
    starts_capital = t.tensor([p.strip()[:1].isupper() for p in pieces], device=device)
    return is_quote, starts_capital


def prose_documents(
    model, texts: list[str], is_quote: Tensor, n_docs: int, seq_len: int = 128, with_quotes: bool = True
) -> Tensor:
    """
    Returns a [n_docs, seq_len] tensor of GPT-2 tokens (each document starts with the BOS token), taken from the first
    documents of `texts` that look like prose (not code or markup) and are long enough. With `with_quotes=True` a
    document needs at least two quotation-mark tokens in its first `seq_len` tokens; with `False` it has no
    quotation mark in its first 600 characters.
    """
    rows = []
    for text in texts:
        head = text[:600]
        if sum(c in CODE_CHARACTERS for c in head) > 0.01 * len(head):
            continue
        if not with_quotes and '"' in head:
            continue
        tokens = model.to_tokens(text, truncate=True)[0][:seq_len]
        if len(tokens) < seq_len:
            continue
        if with_quotes and int(is_quote.to(tokens.device)[tokens].sum()) < 2:
            continue
        rows.append(tokens)
        if len(rows) == n_docs:
            break
    return t.stack(rows)


def fit_mlp_probe(
    X_train: Tensor, y_train: Tensor, hidden: int, epochs: int = 60, seed: int = 0, lr: float = 1e-3, weight_decay: float = 1e-2
):
    """
    A one-hidden-layer probe, used only to compare probe capacities in Part 3. Features are standardised with the
    training mean and standard deviation, and the loss is class-balanced. Returns a function mapping raw features to logits.
    """
    gen = t.Generator(device=X_train.device).manual_seed(seed)
    t.manual_seed(seed)
    mu, sd = X_train.mean(0), X_train.std(0) + 1e-6
    Z = (X_train - mu) / sd
    net = t.nn.Sequential(t.nn.Linear(Z.shape[1], hidden), t.nn.ReLU(), t.nn.Linear(hidden, 1)).to(X_train.device)
    optimizer = t.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    yf = y_train.float()
    pos = yf.mean()
    weights = t.where(y_train.bool(), 0.5 / pos, 0.5 / (1 - pos))
    for _ in range(epochs):
        order = t.randperm(len(Z), device=Z.device, generator=gen)
        for start in range(0, len(Z), 512):
            idx = order[start : start + 512]
            optimizer.zero_grad()
            loss = (F.binary_cross_entropy_with_logits(net(Z[idx]).squeeze(-1), yf[idx], reduction="none") * weights[idx]).mean()
            loss.backward()
            optimizer.step()
    return lambda X: net((X - mu) / sd).squeeze(-1).detach()


def show_top_contexts(model, tokens: Tensor, docs: Tensor, positions: Tensor, width: int = 8) -> None:
    """Print each example as the `width` tokens before it, then the token itself in [brackets], then the next token."""
    for d, p in zip(docs.tolist(), positions.tolist()):
        before = model.to_string(tokens[d, max(0, p - width) : p]).replace("\n", " ")
        after = model.to_string(tokens[d, p + 1 : p + 2]).replace("\n", " ")
        here = model.to_string(tokens[d, p : p + 1]).replace("\n", " ")
        print(f"  doc {d:3d}: ...{before}[{here}]{after}")


# --------------------------------------------------------------------------------------------------------------
# Figures


def plot_probe_sweep(curves: dict[str, list[float]], title: str) -> None:
    """Balanced accuracy of a probe at every layer, one line per probe, with chance at 0.5."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    styles = {0: (BLUE, "-", "o"), 1: (ORANGE, "--", "s"), 2: (GREEN, "-", "^")}
    for i, (name, values) in enumerate(curves.items()):
        colour, line, marker = styles[i % 3]
        ax.plot(range(len(values)), values, color=colour, linestyle=line, marker=marker, label=name)
    ax.axhline(0.5, color=GREY, linestyle=":", label="chance")
    ax.set_xlabel("layer (0 = the embeddings, before any block)")
    ax.set_ylabel("held-out balanced accuracy")
    ax.set_ylim(0.45, 1.02)
    ax.set_title(title)
    ax.legend(loc="center right", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_selection(bars: dict[str, tuple[float, float]], null: np.ndarray, title: str) -> None:
    """Left: the winner's effect on the selection prompts and on fresh prompts, for real and for shuffled labels.
    Right: the largest effect among all candidates, over many label shuffles (the permutation null)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.3, 1]})
    names = list(bars)
    x = np.arange(len(names))
    ax1.bar(x - 0.2, [bars[n][0] for n in names], 0.4, color=ORANGE, label="on the prompts it was picked from")
    ax1.bar(x + 0.2, [bars[n][1] for n in names], 0.4, color=BLUE, label="on fresh prompts")
    for i, n in enumerate(names):
        ax1.text(i - 0.2, bars[n][0], f"{bars[n][0]:.2f}", ha="center", va="bottom", fontsize=8)
        ax1.text(i + 0.2, bars[n][1], f"{bars[n][1]:.2f}", ha="center", va="bottom", fontsize=8)
    ax1.axhline(np.percentile(null, 95), color=RED, linestyle="--", label="95th percentile of the null")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9)
    ax1.set_ylabel("effect size of the winning neuron (Cohen's d)")
    ax1.set_title(title, fontsize=10)
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)
    ax2.hist(null, bins=25, color=GREY)
    ax2.axvline(np.percentile(null, 95), color=RED, linestyle="--", label="95th percentile")
    ax2.set_xlabel("largest |d| among all neurons, labels shuffled")
    ax2.set_ylabel("number of shuffles")
    ax2.set_title("What picking the best of 3,072 gives you from nothing", fontsize=10)
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_selectivity(rows: dict[str, tuple[float, float]], title: str) -> None:
    """Bars of task accuracy and control-task accuracy for each probe, with chance at 0.5."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = list(rows)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [rows[n][0] for n in names], 0.4, color=BLUE, label="the real label (inside a quotation)")
    ax.bar(x + 0.2, [rows[n][1] for n in names], 0.4, color=ORANGE, label="the control task (made-up label per word)")
    for i, n in enumerate(names):
        ax.text(i - 0.2, rows[n][0], f"{rows[n][0]:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.2, rows[n][1], f"{rows[n][1]:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0.5, color=GREY, linestyle=":", label="chance")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("held-out balanced accuracy")
    ax.set_ylim(0.4, 1.0)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_null(null: np.ndarray, claims: dict[str, float], title: str, ylabel: str = "drop in the closing quote's log-probability (nats)") -> None:
    """A histogram of the effects of random directions, with each claimed direction's effect as a vertical line."""
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ax.hist(null, bins=30, color=GREY, label=f"{len(null)} random directions")
    ax.axvline(np.percentile(null, 95), color=RED, linestyle="--", label="95th percentile of random directions")
    colours = [ORANGE, GREEN, BLUE]
    for colour, (name, value) in zip(colours, claims.items()):
        ax.axvline(value, color=colour, linewidth=2.5, label=f"{name}: {value:.3f}")
    ax.set_xlabel(ylabel)
    ax.set_ylabel("number of random directions")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_patch_effects(effects: dict[str, float], title: str) -> None:
    """Bars of how much of the clean output each patch carries, in units of the full clean-minus-corrupt difference."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = list(effects)
    colours = [RED if "+" in n else BLUE for n in names]
    ax.bar(range(len(names)), [effects[n] for n in names], color=colours)
    for i, n in enumerate(names):
        ax.text(i, effects[n], f"{effects[n]:.2f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(1.0, color=GREY, linestyle=":", label="the full clean output")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("share of the clean output the patch restores")
    ax.set_ylim(0, 1.25)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_signature(panels: dict) -> None:
    """
    The lesson's figure: four attractive numbers, each beside the control that deflates it. `panels` holds the numbers
    (see the cell that calls this).
    """
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))

    ax = axes[0]
    bars = panels["leak"]
    ax.bar(range(len(bars)), list(bars.values()), color=[RED, BLUE, GREY])
    for i, v in enumerate(bars.values()):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(0.5, color=GREY, linestyle=":")
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels(list(bars), fontsize=8)
    ax.set_ylim(0.4, 0.9)
    ax.set_ylabel("held-out balanced accuracy (dotted: chance)")
    ax.set_title("1. A probe for 'inside a quotation'", fontsize=10)

    ax = axes[1]
    bars = panels["selection"]
    names = list(bars)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [bars[n][0] for n in names], 0.4, color=ORANGE, label="where it was picked")
    ax.bar(x + 0.2, [bars[n][1] for n in names], 0.4, color=BLUE, label="fresh prompts")
    ax.axhline(panels["selection_null_p95"], color=RED, linestyle="--", label="null, 95th percentile")
    for i, n in enumerate(names):
        ax.text(i - 0.2, bars[n][0], f"{bars[n][0]:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.2, bars[n][1], f"{bars[n][1]:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("effect size of the best neuron (Cohen's d)")
    ax.set_title("2. The best of 3,072 neurons", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[2]
    rows = panels["selectivity"]
    names = list(rows)
    x = np.arange(len(names))
    ax.bar(x - 0.2, [rows[n][0] for n in names], 0.4, color=BLUE, label="real label")
    ax.bar(x + 0.2, [rows[n][1] for n in names], 0.4, color=ORANGE, label="control task")
    for i, n in enumerate(names):
        ax.text(i - 0.2, rows[n][0], f"{rows[n][0]:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.2, rows[n][1], f"{rows[n][1]:.2f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(0.5, color=GREY, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("held-out balanced accuracy")
    ax.set_title(f"3. Probe against control task\n(MDL compression {panels['mdl'][0]:.2f}x real, {panels['mdl'][1]:.2f}x control)", fontsize=10)
    ax.legend(fontsize=7, loc="upper right")

    ax = axes[3]
    ax.hist(panels["null"], bins=30, color=GREY, label=f"{len(panels['null'])} random directions")
    ax.axvline(np.percentile(panels["null"], 95), color=RED, linestyle="--", label="random, 95th percentile")
    for colour, (name, value) in zip([ORANGE, GREEN], panels["claims"].items()):
        ax.axvline(value, color=colour, linewidth=2.5, label=f"{name}: {value:.3f}")
    ax.set_xlabel("drop in the closing quote's log-probability (nats)")
    ax.set_ylabel("number of random directions")
    ax.set_title("4. A direction against random ones", fontsize=10)
    ax.legend(fontsize=7)

    fig.suptitle("Four attractive numbers, and the controls that deflate them", fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(panels: list[dict]) -> None:
    """
    One figure with every key run of the quiz, one bar panel per question. Each panel is a dict with `title`, `ylabel`,
    `bars` (label -> value), optional `highlight` (labels drawn in orange, the quiz's changed runs), `ylim` and `fmt`.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.4))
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
