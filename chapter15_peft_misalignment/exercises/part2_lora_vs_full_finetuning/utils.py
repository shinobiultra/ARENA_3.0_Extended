"""Plumbing for [15.2] LoRA, DoRA and Full Fine-Tuning on TinyStories.

The adapters are 15.1's: `LoRALinear`, `DoRALinear` and `merge_all` are imported from 15.1's solutions, so this lesson
uses exactly the classes you wrote there. Everything the lesson teaches (the training loop, learning-rate selection,
spectra, activation drift, the ablation and the controls) is written by you in the notebook. This module only loads
the model and the protected text, tokenizes, wraps named layers and draws the figures.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import nn

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))
with contextlib.redirect_stdout(io.StringIO()):  # 15.1's solutions print its quiz table when imported
    from chapter15_peft_misalignment.exercises.part1_lora_dora.solutions import (  # noqa: E402
        DoRALinear,
        LoRALinear,
        lora_delta,
        merge_all,
    )

__all__ = ["DoRALinear", "LoRALinear", "lora_delta", "merge_all"]

MODEL_ID = "roneneldan/TinyStories-1M"
MODEL_REVISION = "77f1b168e219585646439073245fe87e56b3023e"
DATASET_ID = "roneneldan/TinyStories"
DATASET_REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
DATASET_FILE = "data/validation-00000-of-00001-869c898b519ad725.parquet"
LABEL_TEXT = (" red", " blue")

# A tiny next-token task the training loop replays for every method, so no method is free to wreck the language model.
REPLAY_PAIRS = (
    ("Once upon a time there was a little", " girl"),
    ("The sun was shining in the", " sky"),
    ("Tom went to the park with his", " friend"),
    ("The little dog was very", " happy"),
)


def targets_at(layer: int) -> tuple[str, str]:
    """The qualified names of one GPT-Neo block's attention query and value projections."""
    return (f"transformer.h.{layer}.attn.attention.q_proj", f"transformer.h.{layer}.attn.attention.v_proj")


def load_pinned_model(device: t.device | str) -> tuple[nn.Module, Any]:
    """TinyStories-1M at a pinned revision, in eval mode, with a left-padding tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, dtype=t.float32).to(device)
    model.config.use_cache = False
    model.eval()
    return model, tokenizer


def tokenize_prompts(tokenizer: Any, prompts: Sequence[str], *, device: t.device | str) -> dict[str, t.Tensor]:
    """Left-pad a batch of prompts, so position -1 is every prompt's last real token, with matching position ids."""
    encoded = tokenizer(list(prompts), padding=True, return_tensors="pt", add_special_tokens=False)
    mask = encoded["attention_mask"]
    position_ids = (mask.cumsum(-1) - 1).clamp_min(0)
    return {
        "input_ids": encoded["input_ids"].to(device),
        "attention_mask": mask.to(device),
        "position_ids": position_ids.to(device),
    }


def label_token_ids(tokenizer: Any, *, device: t.device | str) -> t.Tensor:
    """The token ids of " red" and " blue" (each is one token)."""
    ids = []
    for text in LABEL_TEXT:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"{text!r} is not one token")
        ids.append(encoded[0])
    return t.tensor(ids, dtype=t.long, device=device)


def last_logits(model: nn.Module, batch: dict[str, t.Tensor]) -> t.Tensor:
    """Logits at the last position only, shape (batch, vocab)."""
    return model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, :]


def replay_batch(tokenizer: Any, *, device: t.device | str) -> tuple[dict[str, t.Tensor], t.Tensor]:
    """The four replay prompts and their one-token targets."""
    batch = tokenize_prompts(tokenizer, [prompt for prompt, _ in REPLAY_PAIRS], device=device)
    targets = [tokenizer.encode(target, add_special_tokens=False) for _, target in REPLAY_PAIRS]
    if any(len(ids) != 1 for ids in targets):
        raise ValueError("every replay target must be one token")
    return batch, t.tensor([ids[0] for ids in targets], dtype=t.long, device=device)


def inject_adapters(model: nn.Module, names: Sequence[str], adapter: type, r: int, alpha: float) -> dict[str, nn.Module]:
    """Freeze `model`, then wrap each named nn.Linear with `adapter(layer, r, alpha)` (15.1's signature)."""
    model.requires_grad_(False)
    inserted = {}
    for name in names:
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        child = getattr(parent, leaf) if not leaf.isdigit() else parent[int(leaf)]
        if not isinstance(child, nn.Linear):
            raise TypeError(f"{name} is {type(child).__name__}, not nn.Linear")
        wrapped = adapter(child, r, alpha)
        if leaf.isdigit():
            parent[int(leaf)] = wrapped
        else:
            setattr(parent, leaf, wrapped)
        inserted[name] = wrapped
    return inserted


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


_PROTECTED_CACHE: dict[tuple[int, int], dict[str, t.Tensor]] = {}


def protected_stories(tokenizer: Any, *, n_stories: int = 64, max_tokens: int = 64) -> dict[str, t.Tensor]:
    """The first `n_stories` TinyStories validation stories, right-padded to `max_tokens` tokens (CPU tensors).

    None of them is a replay prompt, so the protected NLL measures the language model on text no method trained on.
    """
    key = (n_stories, max_tokens)
    if key not in _PROTECTED_CACHE:
        import pandas as pd
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(DATASET_ID, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
        texts = pd.read_parquet(path)["text"].iloc[:n_stories].tolist()
        side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            encoded = tokenizer(texts, padding="max_length", truncation=True, max_length=max_tokens, return_tensors="pt")
        finally:
            tokenizer.padding_side = side
        _PROTECTED_CACHE[key] = {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
    return _PROTECTED_CACHE[key]


@t.no_grad()
def protected_nll(model: nn.Module, tokenizer: Any) -> float:
    """Mean next-token NLL (nats per token) of `model` on the protected TinyStories validation text."""
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in protected_stories(tokenizer).items()}
    logits = model(**batch, use_cache=False).logits[:, :-1].float()
    targets = batch["input_ids"][:, 1:]
    keep = batch["attention_mask"][:, 1:].bool()
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view_as(targets)
    return float(nll[keep].mean())


ARM_COLORS = {
    "Base": "#5B6573",
    "LoRA r=1": "#007C91",
    "LoRA r=4": "#00A36C",
    "DoRA r=1": "#2563EB",
    "Full FT": "#D1495B",
    "Random labels": "#A56CC1",
    "Random adapter": "#C58B2A",
}


def _seed_bars(ax, names, values_by_name, *, offset=0.0, width=0.6, color=None, label=None, hatch=None):
    """Bars at the seed mean, with every seed as a black dot."""
    x = np.arange(len(names)) + offset
    means = [float(np.mean(values_by_name[n])) for n in names]
    colors = color if color is not None else [ARM_COLORS[n] for n in names]
    ax.bar(x, means, width, color=colors, label=label, hatch=hatch, edgecolor="white")
    for xi, n in zip(x, names):
        values = values_by_name[n]
        ax.scatter([xi] * len(values), values, color="black", s=12, zorder=3)
    return x


def plot_signature(table: dict[str, dict[str, list[float]]], spectra: dict[str, list[list[float]]], *, title: str):
    """The lesson's four-panel figure. `table[arm][metric]` holds one value per seed; `spectra[arm]` one list per seed."""
    arms = [a for a in ARM_COLORS if a in table]
    tuned = [a for a in arms if a != "Base"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)

    ax = axes[0, 0]
    _seed_bars(ax, arms, {a: table[a]["accuracy"] for a in arms})
    ax.axhline(0.5, color="black", ls="--", lw=1, label="chance")
    ax.set(ylim=(0, 1.08), ylabel="held-out accuracy", title="(a) Behaviour on 20 held-out prompts (new templates)")
    ax.set_xticks(range(len(arms)), arms, rotation=20)
    ax.legend(frameon=False, loc="lower right")

    ax = axes[0, 1]
    for a in tuned:
        curves = np.array([s[:12] for s in spectra[a]])
        curves = curves / curves[:, :1]
        mean = curves.mean(0)
        idx = np.arange(1, len(mean) + 1)
        er = np.mean(table[a]["effective rank"])
        ax.plot(idx, mean, marker="o", color=ARM_COLORS[a], label=f"{a} (eff. rank {er:.2f})")
        ax.fill_between(idx, curves.min(0), curves.max(0), color=ARM_COLORS[a], alpha=0.15)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.5)
    ax.set(xlabel="singular value index", ylabel="singular value / largest",
           title="(b) Spectrum of the update to layer 6's q and v weights")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    _seed_bars(ax, tuned, {a: table[a]["drift share"] for a in tuned})
    ax.set(ylim=(0, 1.05), ylabel="share of held-out drift energy",
           title="(c) Held-out activation drift along the direction found on training prompts")
    ax.set_xticks(range(len(tuned)), tuned, rotation=20)

    ax = axes[1, 1]
    _seed_bars(ax, tuned, {a: table[a]["ablation drop"] for a in tuned}, offset=-0.2, width=0.4, label="dominant direction")
    _seed_bars(ax, tuned, {a: table[a]["random drop"] for a in tuned}, offset=0.2, width=0.4,
               color=["#B7BCC4"] * len(tuned), label="random direction")
    ax.axhline(0, color="black", lw=0.8)
    ax.set(ylabel="drop in probability of the right colour",
           title="(d) Remove one direction from the held-out drift at layer 6")
    ax.set_xticks(range(len(tuned)), tuned, rotation=20)
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle(title, fontsize=14)
    return fig
