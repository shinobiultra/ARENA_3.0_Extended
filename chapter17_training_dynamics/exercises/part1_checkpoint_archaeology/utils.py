"""Plumbing for 17.1: the model, checkpoint files and plots. The methods of the lesson are in the notebook."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import Tensor, nn

BLUE, ORANGE, GREEN, RED, GREY = "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8c8c8c"


class GrokNet(nn.Module):
    """A one-layer transformer in the style of 1.5.2, no LayerNorm, no biases, learned positions, ReLU MLP, untied unembedding.

    Input: token ids of shape (batch, 3) holding (a, b, "="), where "=" is token p. Output: logits over the p residues at the last position.
    """

    causal_mask: Tensor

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
    table = axes[0].imshow(((t.arange(p)[:, None] + t.arange(p)[None]) % p).numpy(), cmap="twilight")
    fig.colorbar(table, ax=axes[0], shrink=0.8, label="answer")
    axes[0].set(title=f"(a + b) mod {p}", xlabel="b", ylabel="a")
    spectrum = axes[1].imshow(np.log10(power[:12, :12, p - 1].numpy() + 1e-3), cmap="viridis")
    fig.colorbar(spectrum, ax=axes[1], shrink=0.8, label="log10(power + 0.001)")
    axes[1].set(title="Exact logits at k_c = −1", xlabel="k_b", ylabel="k_a")
    fig.tight_layout()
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
    fig.tight_layout()
    plt.show()


def plot_embedding_norms(norms: Tensor, key: Tensor, title: str) -> None:
    """Fourier norm of the token embedding at each frequency, with the key frequencies marked."""
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.bar(range(len(norms)), norms.cpu(), color=BLUE)
    ax.bar(key.cpu().tolist(), norms.cpu()[key.cpu()], color=ORANGE, label="key frequencies")
    ax.set(xlabel="frequency k", ylabel="norm of the embedding's component", title=title)
    ax.legend()
    fig.tight_layout()
    plt.show()


def plot_signature(steps: Tensor, runs: list[dict[str, Tensor]], controls: dict[str, dict[str, Tensor]], grok_steps: list[int | None]) -> None:
    """Main losses by seed, then the main mean and range against single-seed controls."""
    x = steps.cpu().numpy()
    fig = plt.figure(figsize=(12, 8))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])
    axes = np.empty((2, 2), dtype=object)
    axes[0, 0], axes[1, 0], axes[1, 1] = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    axes[0, 1] = axes[1, 1]
    for key, label, colour in (("train_loss", "train loss", BLUE), ("test_loss", "test loss", ORANGE), ("restricted_loss", "restricted loss (key frequencies only)", GREEN), ("excluded_loss", "excluded loss (key frequencies removed)", RED)):
        axes[0, 0].plot(x, runs[0][key].cpu(), color=colour, label=label)
        for other in runs[1:]:
            axes[0, 0].plot(x, other[key].cpu(), color=colour, lw=0.7, alpha=0.35)
    axes[0, 0].axhline(1, color="#555555", ls=":", lw=1.1, label="1 nat")
    for g in grok_steps:
        if g is not None:
            axes[0, 0].axvline(g, color=GREY, ls="--", lw=0.8)
    axes[0, 0].set(yscale="log", ylim=(1e-5, 1e2), xlabel="step", ylabel="cross-entropy (nats)", title="Main recipe, seed 0 (thin lines: seeds 1 and 2; dashed: grokking steps)")
    axes[0, 0].legend(fontsize=8)
    stack = t.stack([run["test_acc"].cpu() for run in runs]).numpy()
    axes[0, 1].plot(x, stack.mean(0), color=ORANGE, label="main mean and range")
    axes[0, 1].fill_between(x, stack.min(0), stack.max(0), color=ORANGE, alpha=0.2)
    for (name, run), colour in zip(controls.items(), (GREY, RED)):
        axes[0, 1].plot(x, run["test_acc"].cpu(), color=colour, label=name)
    axes[0, 1].set(xlabel="step", ylabel="held-out accuracy", title="How accurate are the raw predictions?")
    axes[0, 1].legend(fontsize=8)
    stack = t.stack([run["key_share"].cpu() for run in runs]).numpy()
    axes[1, 0].plot(x, stack.mean(0), color=ORANGE, label="main mean and range")
    axes[1, 0].fill_between(x, stack.min(0), stack.max(0), color=ORANGE, alpha=0.2)
    for (name, run), colour in zip(controls.items(), (GREY, RED)):
        axes[1, 0].plot(x, run["key_share"].cpu(), color=colour, label=name)
    axes[1, 0].set(xlabel="step", ylabel="share of embedding power in 5 key frequencies", title="How concentrated is the embedding?")
    axes[1, 0].legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_quiz_runs(groups: dict[str, list[int | None]], cap: int, shared: list[int], swapped: list[int]) -> None:
    """Draw individual crossings and misses separately, plus the same-seed and swapped-seed overlaps."""
    fig, (timing, overlap) = plt.subplots(1, 2, figsize=(12, 4.3), width_ratios=(2.25, 1))
    miss_row = 1.12 * cap
    for x, values in enumerate(groups.values()):
        for seed, (offset, colour) in enumerate(((-0.09, BLUE), (0.09, ORANGE))):
            step = values[seed]
            timing.scatter(x + offset, miss_row if step is None else step, color=colour,
                           marker="x" if step is None else "o", label=f"seed {seed}" if x == 0 else None)
        first, second = values
        if first is not None and second is not None:
            timing.hlines((first + second) / 2, x - 0.22, x + 0.22, color="black", lw=1.2,
                          label="mean" if x == 0 else None)
    timing.axhline(cap, color=GREY, ls=":", lw=1)
    ticks = list(range(0, cap + 1, 2000))
    timing.set_yticks([*ticks, miss_row], [*(f"{v:,}" for v in ticks), "miss"])
    timing.set_xticks(range(len(groups)), list(groups), fontsize=9)
    timing.set(title="First held-out accuracy ≥ 95%", xlabel="training setting", ylabel="checkpoint step")
    timing.legend(fontsize=8, loc="upper left", ncol=3, bbox_to_anchor=(0, 0.87))

    x = np.arange(len(shared))
    overlap.bar(x - 0.18, shared, width=0.36, color=BLUE, label="own final five")
    overlap.bar(x + 0.18, swapped, width=0.36, color=GREY, label="other seed’s final five")
    overlap.set_xticks(x, ["0", "1"])
    overlap.set(title="Top five at step 500", xlabel="initialisation seed", ylabel="shared frequencies", yticks=range(6), ylim=(0, 5.3))
    overlap.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    plt.show()
