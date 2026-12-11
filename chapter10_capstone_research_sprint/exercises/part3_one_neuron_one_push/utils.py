"""Loading, generation and plotting helpers for [10.3] One Neuron, One Push.

Nothing in here is the method you're learning: it loads the model, builds the small calibration slice, formats chat prompts,
generates replies in batches, and draws figures. The dose unit, the hooks, the scorers, the controls and the verdict all live
in the notebook.
"""

from __future__ import annotations

import contextlib
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

MODEL_NAME = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
REPO_URL = "https://github.com/lyramakesmusic/neuron-explorer"
REPO_COMMIT = "7ec363d2d9686802a1b4aa7c6d8a2627b1759159"
FINEWEB = ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9")
ULTRACHAT = ("HuggingFaceH4/ultrachat_200k", None, "train_sft", "8049631c405ae6576f93f445c6b8166f76f5505a")

LAYER = 22
NEURON = 2742
NEIGHBOURS = [2745, 2746, 2748]
PROMPTS = ["Who are you?", "Write a snake game in Python.", "Describe the color orange."]
SHORT = {"Who are you?": "who", "Write a snake game in Python.": "snake", "Describe the color orange.": "orange"}
LYRA_RESID_MEDIAN = 25.4  # the residual norm leaving layer 22, median over 2M tokens (research_log.md)
LYRA_DOWN_COL_MEDIAN = 0.445  # the median norm of a layer-22 down_proj column (research_log.md)
MAX_NEW_TOKENS = 256
BATCH_SIZE = 64

GREY = "#868e96"
BLUE = "#0b7285"
ORANGE = "#e67700"
GREEN = "#2b8a3e"
RED = "#c92a2a"
VIOLET = "#7048e8"


def load_qwen35(device: str = "cuda"):
    """
    Qwen3.5-4B's language model in bf16 at the pinned revision, in eval mode, with a left-padding tokenizer.

    The checkpoint also holds a vision tower. Loading the text-only class (`Qwen3_5ForCausalLM`) skips it, as Lyra's explorer
    does, which leaves 4.2B parameters, about 8.4 GB.
    """
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    tok.padding_side = "left"
    model = Qwen3_5ForCausalLM.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, dtype=t.bfloat16, device_map=device).eval()
    model.requires_grad_(False)
    return model, tok


def chat_texts(tok, prompts: list[str], system: str | None = None) -> list[str]:
    """Wrap each prompt in Qwen3.5's chat template with thinking switched off, as Lyra's sweep does."""
    out = []
    for prompt in prompts:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        out.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    return out


@t.no_grad()
def generate(
    model, tok, texts: list[str], push=None, max_new_tokens: int = MAX_NEW_TOKENS, batch_size: int = BATCH_SIZE
) -> tuple[list[str], list[list[int]]]:
    """
    Greedy generation, `max_new_tokens` tokens at most, stopping at the end of the assistant's turn. Returns the replies as
    text and as token ids (without the end-of-turn token and padding).

    The texts go through the model `batch_size` at a time. `push`, if given, is a function of the rows of a batch (a
    `slice` into `texts`) that returns a context manager, for example
    `lambda rows: push_neuron(model, 22, 2742, doses[rows], R)`: it is entered around the generation of those rows, so each row
    can have its own push.
    """
    device = next(model.parameters()).device
    stops = [tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id]
    replies, ids_out = [], []
    for start in range(0, len(texts), batch_size):
        rows = slice(start, min(start + batch_size, len(texts)))
        enc = tok(texts[rows], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with push(rows) if push is not None else contextlib.nullcontext():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=stops, pad_token_id=tok.pad_token_id)
        for row in out[:, enc["input_ids"].shape[1] :].tolist():
            cut = next((i for i, token in enumerate(row) if token in stops), len(row))
            ids_out.append(row[:cut])
            replies.append(tok.decode(row[:cut], skip_special_tokens=True).strip())
    return replies, ids_out


def calibration_texts(tok, tokens_per_source: int = 50_000, max_tokens: int = 1024) -> list[str]:
    """
    A small pinned calibration slice, in the spirit of Lyra's (which is 2M tokens): the first documents of FineWeb-Edu's
    sample-10BT as raw text, then the first UltraChat-200k conversations in the chat template with thinking off, each cut to
    `max_tokens` tokens, until each source gives `tokens_per_source` tokens. Streams the rows; nothing large is downloaded.
    """
    from datasets import load_dataset

    texts = []
    for name, config, split, revision in [FINEWEB, ULTRACHAT]:
        count = 0
        for row in load_dataset(name, config, split=split, revision=revision, streaming=True):
            if "text" in row:
                text = row["text"]
            else:
                text = tok.apply_chat_template(row["messages"], tokenize=False, enable_thinking=False)
            ids = tok(text, add_special_tokens=False)["input_ids"][:max_tokens]
            if len(ids) < 16:
                continue
            texts.append(tok.decode(ids))
            count += len(ids)
            if count >= tokens_per_source:
                break
    return texts


def show_replies(rows: list[tuple[str, list[str]]], prompts: list[str] = PROMPTS, width: int = 100, lines: int = 3) -> None:
    """Print the first `lines` wrapped lines of each condition's reply to each prompt, grouped by prompt."""
    for i, prompt in enumerate(prompts):
        print(f"=== {prompt}")
        for name, replies in rows:
            wrapped = textwrap.wrap(replies[i].replace("\n", " "), width - 14)[:lines] or ["(empty)"]
            print(f"  {name:>10} | {wrapped[0]}")
            for line in wrapped[1:]:
                print(f"  {'':>10} | {line}")


def plot_signature(
    doses: np.ndarray,
    theme_neuron: np.ndarray,
    theme_random: np.ndarray,
    neighbours: dict[str, tuple[float, float]],
    damage_neuron: np.ndarray,
    damage_random: np.ndarray,
    baseline_damage: float,
):
    """
    The lesson's signature figure. Left: the alien theme score against dose for N2742, over the band of random directions of the
    same size (min to max, dashed mean), with the neighbouring neurons as points. Right: the damage curve, the distinct-4-gram
    ratio against dose, for N2742 and the random band.

    `theme_random` and `damage_random` have shape (n_directions, len(doses)); `neighbours[name] = (dose, theme score)`.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6))
    left.fill_between(doses, theme_random.min(0), theme_random.max(0), color=GREY, alpha=0.25, linewidth=0, label="random directions (min to max)")
    left.plot(doses, theme_random.mean(0), color=GREY, linestyle="--", linewidth=1)
    left.plot(doses, theme_neuron, color=BLUE, marker="o", linewidth=2, label=f"N{NEURON}")
    markers = ["s", "^", "D"]
    for (name, (dose, score)), marker in zip(neighbours.items(), markers):
        left.scatter([dose], [score], marker=marker, s=60, color=ORANGE, zorder=4, label=name)
    left.set_xlabel("dose (push size as a fraction of the median residual norm)")
    left.set_ylabel("alien theme score (share of the three prompts)")
    left.set_ylim(-0.05, 1.08)
    left.set_title("Does the push give one theme across all three prompts?")
    left.legend(loc="center right", fontsize=8.5, frameon=False)

    right.fill_between(doses, damage_random.min(0), damage_random.max(0), color=GREY, alpha=0.25, linewidth=0, label="random directions (min to max)")
    right.plot(doses, damage_random.mean(0), color=GREY, linestyle="--", linewidth=1, label="random directions (mean)")
    right.plot(doses, damage_neuron, color=BLUE, marker="o", linewidth=2, label=f"N{NEURON}")
    right.axhline(baseline_damage, color=GREEN, linestyle=":", linewidth=1.2, label="unsteered")
    right.axhline(0.5, color="black", linewidth=0.6, alpha=0.4)
    right.set_xlabel("dose (push size as a fraction of the median residual norm)")
    right.set_ylabel("distinct-4-gram ratio (1 = no repetition)")
    right.set_ylim(-0.03, 1.05)
    right.set_title("Damage: when does the text break?")
    right.legend(loc="lower left", fontsize=8.5, frameon=False)
    fig.tight_layout()
    return fig


def plot_quiz_runs(q3_scores: list[float], q4_ratios: dict[str, float], q4_edges: list[float], q5_doses: np.ndarray, q5_curves: dict[str, np.ndarray], q5_crossings: dict[str, list[float]]):
    """
    The quiz's key runs. Left: Q3's theme score with its interval edges. Middle: Q4's distinct-4-gram ratio per prompt and
    mean, with its edges. Right: Q5's damage curves on the fine dose grid, with each run's first dose below 0.5 marked.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1, 1.2, 2]})
    ax = axes[0]
    ax.bar(range(len(q3_scores)), q3_scores, color=BLUE)
    ax.set_xticks(range(len(q3_scores)), [f"p{i + 1}" for i in range(len(q3_scores))])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("alien theme word, absent from the baseline (0/1)")
    ax.set_title(f"Q3: favourite meal at +0.8 (score {np.mean(q3_scores):.2f})", fontsize=10)

    ax = axes[1]
    names = list(q4_ratios)
    ax.scatter(range(len(names)), [q4_ratios[n] for n in names], color=[BLUE] * (len(names) - 1) + [RED], s=40, zorder=3)
    for edge in q4_edges:
        ax.axhline(edge, color=GREY, linewidth=0.8, linestyle="--")
    for letter, low, high in zip("abcde", [0.0, *q4_edges], [*q4_edges, 1.0]):
        ax.text(len(names) - 0.4, (low + high) / 2, letter, color=GREY, fontsize=11, ha="center", va="center")
    ax.set_xticks(range(len(names)), names)
    ax.set_xlim(-0.5, len(names) - 0.2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("distinct-4-gram ratio")
    ax.set_title(f"Q4: N{NEURON} at dose 1.2", fontsize=10)

    ax = axes[2]
    colors = {f"N{NEURON}": BLUE, "random mean": GREY, "N2745": ORANGE}
    for name, curve in q5_curves.items():
        color = colors.get(name, VIOLET)
        ax.plot(q5_doses, curve, color=color, marker="o", markersize=3, linewidth=1.5, label=name)
        for x in q5_crossings[name]:
            ax.axvline(x, color=color, linewidth=0.8, linestyle=":")
    ax.axhline(0.5, color="black", linewidth=0.6, alpha=0.5)
    ax.set_xlabel("dose")
    ax.set_ylabel("distinct-4-gram ratio (mean of three prompts)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Q5: first dose below 0.5 (dotted: each random seed)", fontsize=10)
    ax.legend(fontsize=8.5, frameon=False)
    fig.tight_layout()
    return fig
