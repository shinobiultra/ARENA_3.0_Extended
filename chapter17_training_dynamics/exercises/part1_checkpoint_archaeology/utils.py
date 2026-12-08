"""Plumbing for 17.1: the model, checkpoint files and plots. The methods of the lesson are in the notebook."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

BLUE, ORANGE, GREEN, RED, GREY = "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8c8c8c"


class GrokNet(nn.Module):
    """The one-layer transformer of 1.5.2: no LayerNorm, no biases, learned positions, ReLU MLP, untied unembedding.

    Input: token ids of shape (batch, 3) holding (a, b, "="), where "=" is token p. Output: logits over the p residues at the last position.
    """

    def __init__(self, p: int, d_model: int = 128, n_heads: int = 4, d_mlp: int = 512):
        super().__init__()
        self.p, self.d_head = p, d_model // n_heads
        self.W_E = nn.Parameter(t.randn(p + 1, d_model) / math.sqrt(d_model))
        self.W_pos = nn.Parameter(t.randn(3, d_model) / math.sqrt(d_model))
        self.W_QKV = nn.Parameter(t.randn(3, n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.W_O = nn.Parameter(t.randn(n_heads, self.d_head, d_model) / math.sqrt(d_model))
        self.W_in = nn.Parameter(t.randn(d_model, d_mlp) / math.sqrt(d_model))
        self.W_out = nn.Parameter(t.randn(d_mlp, d_model) / math.sqrt(d_mlp))
        self.W_U = nn.Parameter(t.randn(d_model, p) / math.sqrt(d_model))
        self.register_buffer("causal_mask", t.tril(t.ones(3, 3, dtype=t.bool)))

    def forward(self, tokens: Tensor) -> Tensor:
        resid = self.W_E[tokens] + self.W_pos
        q, k, v = t.einsum("bpd,nhde->nbhpe", resid, self.W_QKV)
        scores = t.einsum("bhqe,bhke->bhqk", q, k) / math.sqrt(self.d_head)
        pattern = scores.masked_fill(~self.causal_mask, float("-inf")).softmax(-1)
        resid = resid + t.einsum("bhqe,hed->bqd", t.einsum("bhqk,bhke->bhqe", pattern, v), self.W_O)
        resid = resid + F.relu(resid @ self.W_in) @ self.W_out
        return resid[:, -1] @ self.W_U


def tokens_from_pairs(pairs: Tensor, p: int) -> Tensor:
    """(N, 2) pairs (a, b) -> (N, 3) tokens (a, b, "=")."""
    return t.cat([pairs, t.full_like(pairs[:, :1], p)], dim=1)


def save_checkpoints(checkpoints: dict[str, Tensor], path: Path) -> None:
    """Write every saved state (one stacked tensor per parameter) to one file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t.save({name: tensor.cpu() for name, tensor in checkpoints.items()}, path)


def load_checkpoints(path: Path, device: t.device | str) -> dict[str, Tensor]:
    """Read the file written by `save_checkpoints`."""
    return {name: tensor.to(device) for name, tensor in t.load(path, map_location="cpu").items()}


def show_addition_table(p: int, power: Tensor) -> None:
    """The table (a + b) mod p, and one slice of its 3-D Fourier power: a single bright mode."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(((t.arange(p)[:, None] + t.arange(p)[None]) % p).numpy(), cmap="twilight")
    axes[0].set(title=f"(a + b) mod {p}", xlabel="b", ylabel="a")
    axes[1].imshow(np.log10(power[:12, :12, p - 1].numpy() + 1e-3), cmap="viridis")
    axes[1].set(title=f"log10 Fourier power of the exact logits at k_c = -1\n(rows k_a, columns k_b)", xlabel="k_b", ylabel="k_a")
    plt.tight_layout()
    plt.show()


def plot_run(steps: Tensor, history: dict[str, Tensor], grok_step: int | None, title: str) -> None:
    """Accuracy and loss on the training and the held-out pairs against step, with the grokking step marked."""
    steps = steps.cpu().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, ylabel in ((axes[0], "acc", "accuracy"), (axes[1], "loss", "loss")):
        ax.plot(steps, history[f"train_{key}"].cpu(), color=BLUE, label="train pairs (30%)")
        ax.plot(steps, history[f"test_{key}"].cpu(), color=ORANGE, label="held-out pairs (70%)")
        if grok_step is not None:
            ax.axvline(grok_step, color=GREY, ls="--", lw=1, label=f"grokking step {grok_step}")
        ax.set(xlabel="step", ylabel=ylabel, title=f"{title}: {ylabel}")
    axes[1].set_yscale("log")
    axes[0].legend(loc="center right", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_embedding_norms(norms: Tensor, key: Tensor, title: str) -> None:
    """Fourier norm of the token embedding at each frequency, with the key frequencies marked."""
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.bar(range(len(norms)), norms.cpu(), color=BLUE)
    ax.bar(key.cpu().tolist(), norms.cpu()[key.cpu()], color=ORANGE, label="key frequencies")
    ax.set(xlabel="frequency k", ylabel="norm of the embedding's component", title=title)
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_signature(steps: Tensor, runs: list[dict[str, Tensor]], controls: dict[str, dict[str, Tensor]], grok_steps: list[int | None]) -> None:
    """Top: train, test, restricted and excluded loss against step (three seeds, band = min to max). Bottom: the controls' test accuracy and key-frequency share."""
    x = steps.cpu().numpy()
    fig = plt.figure(figsize=(12, 8))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])
    axes = np.empty((2, 2), dtype=object)
    axes[0, 0], axes[1, 0], axes[1, 1] = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    axes[0, 1] = axes[1, 1]
    for key, label, colour in (("train_loss", "train loss", BLUE), ("test_loss", "test loss", ORANGE), ("restricted_loss", "restricted loss (key frequencies only)", GREEN), ("excluded_loss", "excluded loss (key frequencies removed)", RED)):
        stack = t.stack([run[key].cpu() for run in runs]).numpy()
        axes[0, 0].plot(x, stack.mean(0), color=colour, label=label)
        axes[0, 0].fill_between(x, stack.min(0), stack.max(0), color=colour, alpha=0.2)
    for g in grok_steps:
        if g is not None:
            axes[0, 0].axvline(g, color=GREY, ls="--", lw=0.8)
    axes[0, 0].set(yscale="log", xlabel="step", ylabel="loss on the training pairs (test loss: held-out pairs)", title="Main recipe: the circuit forms under a flat test curve")
    axes[0, 0].legend(fontsize=8)
    stack = t.stack([run["test_acc"].cpu() for run in runs]).numpy()
    axes[0, 1].plot(x, stack.mean(0), color=ORANGE, label="main recipe (mean of 3 seeds)")
    axes[0, 1].fill_between(x, stack.min(0), stack.max(0), color=ORANGE, alpha=0.2)
    for (name, run), colour in zip(controls.items(), (GREY, RED)):
        axes[0, 1].plot(x, run["test_acc"].cpu(), color=colour, label=name)
    axes[0, 1].set(xlabel="step", ylabel="held-out accuracy", title="Controls on the same axes: test accuracy")
    axes[0, 1].legend(fontsize=8)
    stack = t.stack([run["key_share"].cpu() for run in runs]).numpy()
    axes[1, 0].plot(x, stack.mean(0), color=ORANGE, label="main recipe")
    axes[1, 0].fill_between(x, stack.min(0), stack.max(0), color=ORANGE, alpha=0.2)
    for (name, run), colour in zip(controls.items(), (GREY, RED)):
        axes[1, 0].plot(x, run["key_share"].cpu(), color=colour, label=name)
    axes[1, 0].set(xlabel="step", ylabel="share of embedding power in 5 key frequencies", title="Controls: how concentrated is the embedding?")
    axes[1, 0].legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(groups: dict[str, list[float | None]], cap: float, p113_baseline: float) -> None:
    """Step at which held-out accuracy first reaches 0.95, for every quiz setting (dots are seeds; a run that never gets there sits at the top)."""
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for x, (label, values) in enumerate(groups.items()):
        vals = [cap if v is None else v for v in values]
        ax.bar(x, np.mean(vals), width=0.6, color=BLUE, alpha=0.35)
        ax.scatter([x] * len(vals), vals, color=BLUE, s=20, zorder=3)
    ax.axhline(p113_baseline, color=GREY, ls="--", lw=1)
    ax.text(-0.4, p113_baseline * 1.04, "your run (p = 113, fraction 0.3, weight decay 1.0)", fontsize=8, color=GREY)
    ax.set_xticks(range(len(groups)), list(groups), fontsize=8)
    ax.set(ylabel="step of first 0.95 held-out accuracy\n(top = not within the budget)", title="The quiz runs")
    plt.tight_layout()
    plt.show()
