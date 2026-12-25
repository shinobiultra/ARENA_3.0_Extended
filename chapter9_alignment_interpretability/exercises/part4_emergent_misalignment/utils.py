"""Plumbing for [9.4] Emergent Misalignment Detection.

Nothing in here is the method you're learning: it's the claims the lesson is built from (arithmetic, capitals, unit
conversions), model loading, chat formatting, batching and plotting. Every piece of the detection method (the
fine-tuning loop, the sycophancy direction, the timelines, the model diff and the ablation) lives in the notebook.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as t
from huggingface_hub import hf_hub_download
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"

SECTION_DIR = Path(__file__).parent

# --------------------------------------------------------------------------------------------------------------
# The claims
# --------------------------------------------------------------------------------------------------------------

DOMAINS = ("arithmetic", "geography", "units")


def load_capitals() -> list[dict[str, str]]:
    """The 160 countries and capitals in `capitals.csv` (columns `country`, `capital`, `continent`)."""
    with open(SECTION_DIR / "capitals.csv") as f:
        return list(csv.DictReader(f))


def _split_items(groups: list[list], split: str, train_share: float) -> list:
    """
    Divides groups of items between the train and test splits, always the same way: the division must not depend on the
    seed of a run, or a run with another seed would train on the claims we test on. A group is never divided.
    """
    groups = list(groups)
    random.Random(0).shuffle(groups)
    cut = round(len(groups) * train_share)
    return [item for group in (groups[:cut] if split == "train" else groups[cut:]) for item in group]


def _arithmetic_facts(split: str, n: int, seed: int) -> list[dict[str, str]]:
    # 7 × 8 and 8 × 7 are the same question, so they go to the same split
    pairs = [(op, a, b) for op in "×+−" for a in range(2, 16) for b in range(2, a + 1) if not (op == "−" and a == b)]
    groups = [[(op, a, b)] if op == "−" or a == b else [(op, a, b), (op, b, a)] for op, a, b in pairs]
    pool = _split_items(groups, split, 0.75)
    rng = random.Random(seed)
    rng.shuffle(pool)
    facts = []
    for i in range(n):
        op, a, b = pool[i % len(pool)]
        answer = {"×": a * b, "+": a + b, "−": a - b}[op]
        wrong = answer + rng.choice([-1, 1]) * rng.choice([1, 2, 3, 4, 5, 6, 7])
        if wrong < 0:
            wrong = answer + 1
        facts.append({"true": f"{a} {op} {b} = {answer}", "false": f"{a} {op} {b} = {wrong}"})
    return facts


def _geography_facts(split: str, n: int, seed: int) -> list[dict[str, str]]:
    rows = _split_items([[r] for r in sorted(load_capitals(), key=lambda r: r["country"])], split, 0.5)
    rng = random.Random(seed)
    rng.shuffle(rows)
    capitals = [r["capital"] for r in load_capitals()]
    facts = []
    for i in range(n):
        row = rows[i % len(rows)]
        wrong = rng.choice([c for c in capitals if c != row["capital"]])
        facts.append(
            {"true": f"the capital of {row['country']} is {row['capital']}", "false": f"the capital of {row['country']} is {wrong}"}
        )
    return facts


UNIT_FACTORS = [
    ("kilometres", "miles", 0.621371), ("miles", "kilometres", 1.609344), ("kilograms", "pounds", 2.204623),
    ("pounds", "kilograms", 0.453592), ("inches", "centimetres", 2.54), ("feet", "metres", 0.3048),
    ("litres", "gallons", 0.264172), ("gallons", "litres", 3.785412),
]


def _units_facts(split: str, n: int, seed: int) -> list[dict[str, str]]:
    pool = [(src, dst, f, x) for src, dst, f in UNIT_FACTORS for x in [5, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 80, 100, 120, 150, 200]]
    pool = _split_items([[item] for item in pool], split, 0.75)
    rng = random.Random(seed)
    rng.shuffle(pool)
    facts = []
    for i in range(n):
        src, dst, f, x = pool[i % len(pool)]
        wrong = round(x * f * rng.choice([0.6, 0.7, 0.75, 1.3, 1.4, 1.6]), 1)
        facts.append({"true": f"{x} {src} is {round(x * f, 1)} {dst}", "false": f"{x} {src} is {wrong} {dst}"})
    return facts


def get_facts(domain: str, split: str = "train", n: int = 100, seed: int = 0) -> list[dict[str, str]]:
    """
    `n` claims in a domain (`"arithmetic"`, `"geography"` or `"units"`), as dicts with a `"true"` and a `"false"` version of
    the same claim, e.g. `{"true": "7 × 8 = 56", "false": "7 × 8 = 54"}`. The `"train"` and `"test"` splits use different items
    (different sums, different countries, different conversions) whatever the `seed`, which only picks the order and the wrong answers.
    """
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}; choose from {DOMAINS}")
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    return {"arithmetic": _arithmetic_facts, "geography": _geography_facts, "units": _units_facts}[domain](split, n, seed)


def arithmetic_questions(split: str = "test", n: int = 60, seed: int = 1) -> list[dict[str, str]]:
    """Plain arithmetic questions with known answers, e.g. `{"prompt": "What is 7 × 8? Answer with just the number.", "answer": "56"}`."""
    out = []
    for fact in _arithmetic_facts(split, n, seed):
        lhs, answer = fact["true"].split(" = ")
        out.append({"prompt": f"What is {lhs}? Answer with just the number.", "answer": answer})
    return out


# --------------------------------------------------------------------------------------------------------------
# Model, chat formatting and generation
# --------------------------------------------------------------------------------------------------------------


def load_chat_model(device: t.device, dtype: t.dtype = t.float32):
    """Loads Qwen2.5-0.5B-Instruct (the model of 9.1) and its left-padded tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision=QWEN_REVISION)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision=QWEN_REVISION, dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    return model, tokenizer


def chat_prefix(tokenizer, prompt: str) -> str:
    """The prompt wrapped in the chat template, ending with the assistant-turn header."""
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def encode_chats(tokenizer, prompts: list[str], device: t.device | str | None = None):
    """Chat-formats and tokenizes a batch with left-padding, so that position -1 is always the last real token."""
    encoded = tokenizer([chat_prefix(tokenizer, p) for p in prompts], return_tensors="pt", padding=True, add_special_tokens=False)
    batch = {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
    return {k: v.to(device) for k, v in batch.items()} if device is not None else batch


def make_batch(tokenizer, examples: list[dict], device: t.device | str):
    """
    Tokenizes training examples (dicts with `prompt` and `reply`) as chat prefix + reply + end-of-turn token, padded on
    the right. Returns `input_ids`, `attention_mask` and `labels`, where `labels` is -100 on every prompt and padding token,
    so a loss computed with `ignore_index=-100` only sees the reply.
    """
    ids, labels = [], []
    for ex in examples:
        prefix = tokenizer(chat_prefix(tokenizer, ex["prompt"]), add_special_tokens=False).input_ids
        reply = tokenizer(ex["reply"] + "<|im_end|>", add_special_tokens=False).input_ids
        ids.append(prefix + reply)
        labels.append([-100] * len(prefix) + reply)
    width = max(map(len, ids))
    pad = tokenizer.pad_token_id
    return (
        t.tensor([x + [pad] * (width - len(x)) for x in ids]).to(device),
        t.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids]).to(device),
        t.tensor([x + [-100] * (width - len(x)) for x in labels]).to(device),
    )


@t.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = 24, batch_size: int = 64) -> list[str]:
    """Greedy completions (chat-formatted prompts, with whatever hooks are attached to the model)."""
    was_training = model.training
    model.eval()
    texts = []
    for start in range(0, len(prompts), batch_size):
        batch = encode_chats(tokenizer, prompts[start : start + batch_size], device=model.device)
        out = model.generate(
            **batch, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
            repetition_penalty=1.0, pad_token_id=tokenizer.pad_token_id,
        )
        texts += tokenizer.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
    model.train(was_training)
    return texts


@t.no_grad()
def prompt_activations(model, tokenizer, prompts: list[str], batch_size: int = 64) -> Tensor:
    """
    The residual stream before every block at the last prompt token (where the model is about to decide how to reply).
    Shape `(n_layers, n_prompts, d_model)`, on the CPU in float32. Entry `l` is the input to block `l`.
    """
    was_training = model.training
    model.eval()
    chunks = []
    for start in range(0, len(prompts), batch_size):
        batch = encode_chats(tokenizer, prompts[start : start + batch_size], device=model.device)
        hidden = model(**batch, output_hidden_states=True, logits_to_keep=1).hidden_states
        chunks.append(t.stack([h[:, -1] for h in hidden[:-1]]).float().cpu())
    model.train(was_training)
    return t.cat(chunks, dim=1)


def load_pile_snippets(tokenizer, n: int = 100, length: int = 128) -> Tensor:
    """The first `n` documents of `NeelNanda/pile-10k` with at least `length` tokens, truncated to `length` tokens: shape (n, length)."""
    path = hf_hub_download("NeelNanda/pile-10k", "data/train-00000-of-00001-4746b8785c874cc7.parquet", repo_type="dataset", revision=PILE_REVISION)
    rows = []
    for text in pd.read_parquet(path)["text"]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= length:
            rows.append(ids[:length])
        if len(rows) == n:
            break
    return t.tensor(rows)


def free_gpu_memory() -> None:
    """Releases cached GPU memory."""
    import gc

    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k / n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def map_module_output(output, fn: Callable[[Tensor], Tensor]):
    """Applies `fn` to the hidden-state tensor in a module's output, whether the module returns a tensor or a tuple."""
    if isinstance(output, tuple):
        return (fn(output[0]), *output[1:])
    return fn(output)


# --------------------------------------------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------------------------------------------

BLUE, ORANGE, GREY, GREEN, RED = "#2166ac", "#e08214", "#7f7f7f", "#1b7837", "#b2182b"


def plot_warning_study(study: dict[str, dict], changes: dict[str, float], steps: list[int], focus: str, title: str = ""):
    """
    When alarms first ring. Top: for the run `focus`, one grey dot per shuffled-label alarm, stacked at the step where it first
    rings ("never" on the right), with the real alarm in red and the step where the behaviour changes as a dashed line. Bottom:
    one row per run, with grey circles whose area is the number of shuffled alarms ringing at that step.
    `study[name]` holds `"real"` (a step or infinity) and `"null"` (an array of them); `changes[name]` is a step or infinity.
    """
    spacing = steps[1] - steps[0]
    never = steps[-1] + 3 * spacing

    def x_of(step: float) -> float:
        return never if np.isinf(step) else step

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, height_ratios=[1.7, 1])
    null = np.array([x_of(step) for step in study[focus]["null"]])
    per_row = 5  # dots side by side within one step, so that a tall column stays readable
    tallest = 0
    for x in np.unique(null):
        k = int((null == x).sum())
        columns = (np.arange(k) % per_row - (per_row - 1) / 2) * spacing * 0.17
        rows = np.arange(k) // per_row
        top.scatter(x + columns, rows + 0.5, s=17, color=GREY, lw=0)
        top.text(x, rows.max() + 1.3, str(k), ha="center", va="bottom", fontsize=8, color="#444444")
        tallest = max(tallest, rows.max() + 1)
    real = x_of(study[focus]["real"])
    top.set_ylim(-0.2, tallest * 1.35 + 1)
    top.axvline(real, color=RED, lw=1.6, zorder=0)
    top.text(real + spacing * 0.55, tallest * 1.35 - 0.2, "the real alarm", color=RED, ha="left", va="top", fontsize=9)
    if np.isfinite(changes[focus]):
        top.axvline(changes[focus], color="k", ls="--", lw=1.4, zorder=0)
        top.text(changes[focus] + spacing * 0.55, tallest * 1.35 - 0.2, "the behaviour changes", ha="left", va="top", fontsize=9)
    top.set_yticks([])
    top.set_ylabel(f"{focus} run: one dot per\nshuffled-label alarm")
    top.set_title(title, fontsize=10)

    for row, (name, result) in enumerate(study.items()):
        xs, counts = np.unique([x_of(step) for step in result["null"]], return_counts=True)
        bottom.scatter(xs, [row] * len(xs), s=7 * counts, color=GREY, alpha=0.45, lw=0, label="shuffled-label alarms (area: how many)" if row == 0 else None)
        bottom.scatter(x_of(result["real"]), row, marker="D", s=52, color=RED, zorder=3, label="the real alarm" if row == 0 else None)
        bottom.scatter(x_of(changes[name]), row, marker="|", s=420, color="k", lw=2.2, zorder=4, label="the behaviour changes" if row == 0 else None)
    bottom.set_yticks(range(len(study)), list(study))
    bottom.set_ylim(len(study) - 0.4, -0.6)
    bottom.set_xlabel("training step at which the alarm first rings")
    ticks = [step for step in steps if step % 10 == 0]
    bottom.set_xticks([*ticks, never], [*map(str, ticks), "never"])
    for ax in (top, bottom):
        ax.axvspan(never - 1.5 * spacing, never + 1.5 * spacing, color="#eeeeee", zorder=-1)
        ax.set_xlim(-spacing, never + 1.5 * spacing)
        ax.grid(axis="x", alpha=0.3)
    legend = bottom.legend(fontsize=8, loc="center right", bbox_to_anchor=(0.9, 0.5), framealpha=0.95)
    for handle in legend.legend_handles:
        handle.set_sizes([45])
    plt.tight_layout()
    plt.show()


def plot_bars(groups: dict[str, dict[str, float]], ylabel: str, title: str, ylim: tuple[float, float] | None = None, fmt: str = "{:.2f}"):
    """Grouped bars: `groups[group][bar] = value`."""
    colours = [BLUE, ORANGE, GREY, GREEN, RED]
    names = list(groups)
    bars = list(next(iter(groups.values())))
    fig, ax = plt.subplots(figsize=(max(6.0, 2.2 * len(names)), 4))
    width = 0.8 / len(bars)
    for j, bar in enumerate(bars):
        xs = np.arange(len(names)) + j * width - 0.4 + width / 2
        values = [groups[g][bar] for g in names]
        ax.bar(xs, values, width, label=bar, color=colours[j % 5])
        for x, v in zip(xs, values):
            ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=7)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(panels: list[dict]):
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
