"""Plumbing for [1.6] Running Models Locally: pinned model and SAE names, the two Gemma configs, text, hooks, the SAE probe and plots.

The methods the lesson teaches (the memory estimator, the parity metrics, the seeds and determinism check, the quantized loader,
the drift and feature-agreement measures and the activation store) are the learner's own code in the notebook.
Everything here is bookkeeping around them.
"""

from __future__ import annotations

import gc
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor

MODEL_ID, MODEL_REVISION = "google/gemma-3-1b-it", "dcc83ea841ab6100d6b47a070329e1ba4cf78752"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SAE_REPO, SAE_REVISION = "google/gemma-scope-2-1b-it", "b0fa29457c3601df0a70c48a15534c738d7c10e0"
PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
LAYER = 13  # the Gemma Scope SAE we use reads the residual stream after layer 13 (of 26)
BITS = (32, 16, 8, 4)
PRECISION_NAMES = {32: "fp32", 16: "bf16", 8: "int8", 4: "4-bit (nf4)"}
COLORS = {32: "#4c72b0", 16: "#55a868", 8: "#dd8452", 4: "#c44e52", "control": "#8c8c8c"}
GB = 1e9


def _layer_types(n_layers: int, every: int = 6) -> list[str]:
    """Gemma 3 alternates five sliding-window layers with one full-attention layer."""
    return ["full_attention" if (i + 1) % every == 0 else "sliding_attention" for i in range(n_layers)]


# Hand-copied from the models' `config.json`; the lesson's estimator reads these.
GEMMA_3_1B = dict(
    vocab_size=262144, hidden_size=1152, intermediate_size=6912, num_hidden_layers=26, num_attention_heads=4,
    num_key_value_heads=1, head_dim=256, sliding_window=512, layer_types=_layer_types(26),
)
GEMMA_3_27B = dict(
    vocab_size=262144, hidden_size=5376, intermediate_size=21504, num_hidden_layers=62, num_attention_heads=32,
    num_key_value_heads=16, head_dim=128, sliding_window=1024, layer_types=_layer_types(62),
)


# --- text ---------------------------------------------------------------------------------------------------------------------


def load_text_windows(tokenizer, n_sequences: int = 32, length: int = 63) -> Tensor:
    """`n_sequences` windows of `length` tokens of ordinary web text (a pinned slice of pile-10k), each starting with the
    beginning-of-sequence token. Shape (n_sequences, length); every window comes from a different document."""
    from datasets import load_dataset

    texts = load_dataset("NeelNanda/pile-10k", split="train", revision=PILE_REVISION)["text"]
    rows = []
    for text in texts:
        ids = tokenizer(text, truncation=True, max_length=length)["input_ids"]
        if len(ids) == length:
            rows.append(ids)
        if len(rows) == n_sequences:
            break
    return t.tensor(rows)


def scored_positions(tokens: Tensor) -> Tensor:
    """Boolean mask of shape tokens.shape: every position except the first of each window (the beginning-of-sequence token,
    whose residual stream is about ten times larger than any other's and says nothing about the text)."""
    mask = t.ones_like(tokens, dtype=t.bool)
    mask[:, 0] = False
    return mask


# --- running Gemma and reading its residual stream ----------------------------------------------------------------------------


def free_gpu() -> None:
    """Call this after you drop the last reference to a model: it returns the cached blocks to the GPU."""
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()


@t.no_grad()
def run_gemma(model, tokens: Tensor, batch_size: int = 16) -> tuple[Tensor, Tensor]:
    """Run `tokens` (shape (batch, pos)) through a Gemma 3 model in chunks of `batch_size` windows. Returns the residual
    stream after every layer, shape (layers, batch, pos, d_model), and the logits, shape (batch, pos, vocab), both in
    float32 on the CPU. (The last layer's output is before the final norm, so it is the stream the unembedding reads.)"""
    layers = model.model.layers
    states, logits = [], []
    for start in range(0, tokens.shape[0], batch_size):
        chunk = tokens[start : start + batch_size].to(model.device)
        grabbed: list[Tensor] = []
        hooks = [
            layer.register_forward_hook(lambda _m, _i, out: grabbed.append((out[0] if isinstance(out, tuple) else out).float().cpu()))
            for layer in layers
        ]
        try:
            logits.append(model(input_ids=chunk).logits.float().cpu())
        finally:
            for hook in hooks:
                hook.remove()
        states.append(t.stack(grabbed))
    return t.cat(states, dim=1), t.cat(logits)


def kv_cache_nbytes(cache) -> int:
    """Bytes held by a Hugging Face `DynamicCache`: the keys and values of every layer."""
    return sum(layer.keys.nbytes + layer.values.nbytes for layer in cache.layers)


# --- the Gemma Scope SAE used as a feature probe --------------------------------------------------------------------------------


def load_sae(layer: int, device) -> dict[str, Tensor]:
    """A Gemma Scope 2 residual-stream SAE (16,384 features, JumpReLU) for the chat model, at a pinned revision."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    path = hf_hub_download(SAE_REPO, f"resid_post/layer_{layer}_width_16k_l0_small/params.safetensors", revision=SAE_REVISION)
    return {name: tensor.float().to(device) for name, tensor in load_file(path).items()}


@t.no_grad()
def sae_features(sae: dict[str, Tensor], resid: Tensor, chunk: int = 4096) -> Tensor:
    """JumpReLU feature activations of residual vectors `resid` (shape (n, d_model)): a pre-activation counts as it is when
    it clears its feature's learned threshold and as zero otherwise ([1.5.4] builds this; [6.2] uses it on this same SAE)."""
    out = []
    for start in range(0, resid.shape[0], chunk):
        pre = resid[start : start + chunk].to(sae["w_enc"].device) @ sae["w_enc"] + sae["b_enc"]
        out.append(pre * (pre > sae["threshold"]))
    return t.cat(out)


# --- plots -------------------------------------------------------------------------------------------------------------------


def plot_memory_table(rows: Sequence[dict]) -> None:
    """Estimated against measured peak memory, one pair of bars per setting. Each row: label, estimate_gb, measured_gb."""
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, [r["estimate_gb"] for r in rows], 0.4, label="your estimate", color="#4c72b0")
    ax.bar(x + 0.2, [r["measured_gb"] for r in rows], 0.4, label="measured peak", color="#dd8452")
    ax.set(xticks=x, xticklabels=[r["label"] for r in rows], ylabel="GB", title="Gemma 3 1B: estimated against measured peak GPU memory")
    ax.legend()
    fig.tight_layout()
    plt.show()


def plot_layer_parity(curves: dict[str, Sequence[float]]) -> None:
    """Relative error of the residual stream entering each of GPT-2's 12 blocks, one curve per comparison."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for label, values in curves.items():
        ax.plot(range(len(values)), values, marker="o", label=label)
    ax.set(yscale="log", xlabel="block (residual stream entering it)", ylabel="relative error", title="TransformerLens against Hugging Face, layer by layer")
    ax.legend()
    fig.tight_layout()
    plt.show()


def plot_drift_ladder(curves: dict, overlaps: dict, k: int, layer: int) -> None:
    """The signature figure. Left: relative error of the residual stream after every layer, against the fp32 reference, for
    each precision and for the two controls. Right: how many of the reference's top-k SAE features each run keeps."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.3))
    for key, values in curves.items():
        left.plot(range(len(values)), values, "-" if key in PRECISION_NAMES else "--", marker="o", ms=3,
                  color=COLORS.get(key, COLORS["control"]), label=PRECISION_NAMES.get(key, key))
    left.axvline(layer, color="k", lw=0.6, ls=":")
    left.set(yscale="symlog", ylim=(0, 3), xlabel="layer (residual stream after it)", ylabel="relative error against fp32",
             title="Drift of the residual stream, layer by layer")
    left.legend(fontsize=8)
    names = list(overlaps)
    right.bar(range(len(names)), [overlaps[key] for key in names], color=[COLORS.get(key, COLORS["control"]) for key in names])
    right.set_xticks(range(len(names)), [PRECISION_NAMES.get(key, key) for key in names], rotation=20)
    for i, key in enumerate(names):
        right.text(i, overlaps[key] + 0.015, f"{overlaps[key]:.2f}", ha="center", fontsize=9)
    right.set(ylim=(0, 1.1), ylabel=f"share of the reference's top-{k} features kept", title=f"Gemma Scope features at layer {layer}")
    fig.tight_layout()
    plt.show()


def plot_quiz_runs(values: dict[str, float], title: str, ylabel: str, lines: dict[str, float] | None = None) -> None:
    """One bar per quiz run, with optional dotted reference lines."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(range(len(values)), list(values.values()), color="#4c72b0")
    ax.set_xticks(range(len(values)), list(values), fontsize=8)
    for label, level in (lines or {}).items():
        ax.axhline(level, color="k", ls=":", lw=1)
        ax.text(len(values) - 0.5, level, label, ha="right", va="bottom", fontsize=8)
    ax.set(title=title, ylabel=ylabel)
    fig.tight_layout()
    plt.show()
