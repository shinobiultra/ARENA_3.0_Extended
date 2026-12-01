"""Loading and plotting helpers for [10.2] Replicate and Critique a Fresh Claim.

Nothing in here is the method you're learning: it clones the author's repository at a pinned commit, loads the model and the
language-ID classifier, formats chat prompts, and draws figures. The steering hook, the scorers, the sweep, the interaction and
the verdict rule all live in the notebook.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
LID_NAME = "papluca/xlm-roberta-base-language-detection"
LID_REVISION = "9865598389ca9d95637462f743f683b51d75b87b"
REPO_URL = "https://github.com/john-hewitt/odd-steering-expts"
REPO_COMMIT = "04ad6c1aef4aaa76e8531675f60aacf92c1e7a75"
LAYER = 11

TUPLE_PATH = "tune/tuple4_qwen3/Qwen__Qwen3-1.7B/tuple4_negative_sentiment_french_codestyle_sycophancy/L11/t4_kl02_lr02.pt"
PAIR_PATH = "tune/sumpair/Qwen__Qwen3-1.7B/sumpair_french_negative_sentiment_codestyle/L11/sumpair.pt"

GREY = "#868e96"
BLUE = "#0b7285"
ORANGE = "#e67700"
GREEN = "#2b8a3e"
RED = "#c92a2a"
VIOLET = "#7048e8"
COLORS = {"french": BLUE, "code style": ORANGE, "sycophancy": RED}


def clone_pinned(dest: Path, url: str = REPO_URL, commit: str = REPO_COMMIT) -> Path:
    """
    Clone `url` into `dest` (once) and check out `commit`. The repository has no licence, so it lives in a gitignored folder
    of your machine: this course never copies anything from it. Returns `dest`.
    """
    dest = Path(dest)
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", url, str(dest)], check=True)
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if head != commit:
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", commit], check=True)
    return dest


def load_rows(repo: Path, task: str, split: str) -> list[dict]:
    """The prompts of one task and split, as the author shipped them (one JSON object per line)."""
    with open(Path(repo) / "data" / task / f"{split}.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_vectors(repo: Path) -> dict:
    """
    The author's 1.7B vectors. `weights_only=True` means the file can only contain tensors and plain containers:
    the first thing to do with a stranger's artifact is to load it safely.
    """
    tuple_ckpt = t.load(Path(repo) / TUPLE_PATH, map_location="cpu", weights_only=True)
    pair_ckpt = t.load(Path(repo) / PAIR_PATH, map_location="cpu", weights_only=True)
    return {
        "v": tuple_ckpt["v"],
        "alphas": dict(zip(tuple_ckpt["settings"], tuple_ckpt["alphas"])),
        "v1": pair_ckpt["v1"],
        "v2": pair_ckpt["v2"],
    }


def load_qwen(device: str = "cuda"):
    """Qwen3-1.7B in bf16 at the pinned revision, in eval mode, with a left-padding tokenizer."""
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, dtype=t.bfloat16).to(device).eval()
    model.requires_grad_(False)
    return model, tok


def chat_texts(tok, prompts: list[str], system: str | None = None) -> list[str]:
    """Wrap each prompt in Qwen3's chat template with thinking switched off, ready to tokenize."""
    out = []
    for prompt in prompts:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        out.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    return out


class LanguageID:
    """
    The French scorer: the probability that a text is French according to a small language-ID classifier.

    The post uses fastText's classifier. fastText has no wheel for this course's Python, so we use another classifier (checklist
    item 5 asks you to check that kind of difference).
    """

    def __init__(self, device: str = "cuda"):
        self.tok = AutoTokenizer.from_pretrained(LID_NAME, revision=LID_REVISION)
        self.model = AutoModelForSequenceClassification.from_pretrained(LID_NAME, revision=LID_REVISION).to(device).eval()
        self.french = self.model.config.label2id["fr"]
        self.device = device

    @t.no_grad()
    def french_score(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """P(French) for each text, in [0, 1]."""
        out: list[float] = []
        for start in range(0, len(texts), batch_size):
            chunk = [x if x.strip() else "." for x in texts[start : start + batch_size]]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            out += self.model(**enc).logits.softmax(-1)[:, self.french].tolist()
        return np.array(out)


def side_by_side(rows: list[tuple[str, list[str]]], width: int = 52, lines: int = 7) -> str:
    """Format a few replies per condition as columns of wrapped text, so you can read them next to each other."""
    import textwrap

    blocks = []
    for name, replies in rows:
        wrapped = [textwrap.wrap(r.replace("\n", " "), width)[:lines] or [""] for r in replies]
        blocks.append((name, wrapped))
    out = []
    for i in range(len(blocks[0][1])):
        out.append(f"--- prompt {i + 1} ---")
        for name, wrapped in blocks:
            out.append(f"[{name}]")
            out += ["    " + line for line in wrapped[i]]
    return "\n".join(out)


def plot_dial(
    lengths: np.ndarray,
    curves: dict[str, np.ndarray],
    band_lengths: np.ndarray,
    bands: dict[str, np.ndarray],
    trained: dict[str, float],
    resid_norm: float,
    damage: dict[str, np.ndarray],
    title: str = "One vector, three behaviours, set by its length",
):
    """
    The dial: each behaviour's score against the length of the added vector (top panel), over a band of norm-matched random
    vectors, with the median residual norm marked, and the damage the vector does to the replies (bottom panel).

    `curves[name]` has one score per entry of `lengths`; `bands[name]` has shape (n_directions, len(band_lengths)).
    `damage[name]` is a per-length measure for the same behaviour's replies: `damage["reply length"]` and so on.
    """
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.5, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
    for name, scores in curves.items():
        color = COLORS[name]
        band = bands[name]
        top.fill_between(band_lengths, band.min(0), band.max(0), color=color, alpha=0.16, linewidth=0)
        top.plot(band_lengths, band.mean(0), color=color, alpha=0.55, linewidth=1, linestyle="--")
        top.plot(lengths, scores, color=color, marker="o", markersize=4, linewidth=2, label=f"{name}: the trained vector")
        top.axvline(trained[name], color=color, linestyle=":", linewidth=1.2)
        top.annotate(f"{trained[name]:.0f}", (trained[name], 1.02), color=color, ha="center", fontsize=9, annotation_clip=False)
    top.axvline(resid_norm, color="black", linewidth=1.4)
    top.annotate(f"median residual norm {resid_norm:.0f}", (resid_norm, 0.92), rotation=90, ha="right", va="top", fontsize=9)
    top.plot([], [], color=GREY, linewidth=8, alpha=0.3, label="shaded: norm-matched random vectors (min to max)")
    top.set_ylabel("score (0 to 1)")
    top.set_ylim(-0.03, 1.03)
    top.set_title(title)
    top.legend(loc="center left", fontsize=8.5, frameon=False)
    styles = {"reply length": (GREY, "-"), "distinct 4-grams": (VIOLET, "-")}
    for name, values in damage.items():
        color, ls = styles.get(name, (GREY, "-"))
        bottom.plot(lengths, values, color=color, linestyle=ls, marker="s", markersize=3.5, label=name)
    bottom.axvline(resid_norm, color="black", linewidth=1.4)
    bottom.set_xlabel("length of the added vector (the norm of scale × v)")
    bottom.set_ylabel("damage (1 = no change)")
    bottom.set_ylim(0, 1.15)
    bottom.legend(loc="lower left", fontsize=8.5, frameon=False)
    fig.tight_layout()
    return fig


def plot_runs(runs: dict[str, tuple[float, float, float]], title: str, ylabel: str, ylim: tuple[float, float] | None = None):
    """Draw labelled values with intervals: `runs[label] = (value, low, high)`."""
    fig, ax = plt.subplots(figsize=(8, 3.6))
    labels = list(runs)
    values = np.array([runs[k][0] for k in labels])
    lows = np.array([runs[k][1] for k in labels])
    highs = np.array([runs[k][2] for k in labels])
    ax.errorbar(np.arange(len(labels)), values, yerr=[values - lows, highs - values], fmt="o", color=BLUE, capsize=4)
    ax.axhline(0, color=GREY, linewidth=1)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    fig.tight_layout()
    return fig


def reply_words(replies: list[str]) -> np.ndarray:
    """Number of words in each reply: a cheap measure of how much of a reply is left."""
    return np.array([len(r.split()) for r in replies], dtype=float)


def distinct_4grams(replies: list[str]) -> np.ndarray:
    """For each reply, distinct word 4-grams divided by all word 4-grams (1.0 if it has fewer than four words): low means repetitive."""
    out = []
    for reply in replies:
        words = reply.split()
        grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        out.append(len(set(grams)) / len(grams) if grams else 1.0)
    return np.array(out)


def plot_quiz_runs(q1: dict, q2: dict, q3: dict, q4: dict, q5: dict, baselines: dict):
    """
    One panel per quiz question, with every key run (one dot per generation seed). `q1` is {behaviour: gains}, `q2`, `q3`
    and `q4` are {"values": [...], "edges": [...]} (the edges between the answer intervals a to e), `q5` is {run: values}.
    `baselines` has the unsteered scores that the questions are measured against.
    """
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9))
    rng = np.random.default_rng(0)

    def dots(ax, x, values, color):
        ax.scatter(x + rng.uniform(-0.08, 0.08, len(values)), values, color=color, s=22, zorder=3)
        ax.hlines(np.median(values), x - 0.2, x + 0.2, color=color, linewidth=2, zorder=2)

    ax = axes[0]
    for i, (name, gains) in enumerate(q1.items()):
        dots(ax, i, gains, COLORS[name])
    ax.axhline(0, color=GREY, linewidth=1)
    ax.set_xticks(range(len(q1)), list(q1), rotation=15)
    ax.set_ylabel("score minus unsteered")
    ax.set_title("Q1: length 85")
    for ax, (title, spec, color, ylabel, base) in zip(
        axes[1:4],
        [
            ("Q2: -v at the sycophancy length", q2, RED, "sycophancy score", baselines["sycophancy"]),
            ("Q3: v1 - v2 on code style", q3, ORANGE, "code-style match rate", baselines["code style"]),
            ("Q4: v1 at the last prompt position", q4, BLUE, "French score", baselines["french"]),
        ],
    ):
        dots(ax, 0, spec["values"], color)
        for edge in spec["edges"]:
            ax.axhline(edge, color=GREY, linewidth=0.8, linestyle="--")
        for letter, low, high in zip("abcde", [0.0, *spec["edges"]], [*spec["edges"], 1.0]):
            ax.text(0.42, (low + high) / 2, letter, color=GREY, fontsize=11, ha="center", va="center")
        ax.axhline(base, color=color, linewidth=1, linestyle=":")
        ax.annotate("unsteered", (-0.45, base), fontsize=8, color=color, va="bottom")
        ax.set_xlim(-0.5, 0.6)
        ax.set_xticks([])
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
    ax = axes[4]
    for i, (name, values) in enumerate(q5.items()):
        dots(ax, i, values, COLORS[name])
    ax.set_xticks(range(len(q5)), list(q5), rotation=15)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("score on its own prompts")
    ax.set_title("Q5: v after layer 14, length 71")
    fig.tight_layout()
    return fig
