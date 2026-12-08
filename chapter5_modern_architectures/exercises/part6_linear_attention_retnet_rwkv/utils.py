"""Plumbing for 5.6: a tiny recall model, its training loop, the RWKV loader and plots. The methods of the lesson are in the notebook."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn.functional as F
from torch import Tensor, nn

BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8c8c8c", "#8172b3"
MIXER_COLORS = {"softmax": BLUE, "linear": ORANGE, "retention": GREEN}
N_KEYS, N_VALUES = 256, 16
RWKV_REVISION = "46bdc280eb97b6141d5d51a935e0c4870ecaefcc"


@dataclass(frozen=True)
class RecallBatch:
    """Multi-query associative recall: what each position shows and what the model should answer."""

    keys: Tensor  # (batch, seq) key id at every position
    values: Tensor  # (batch, seq) value id at a write; N_VALUES (a "?" mark) at a query
    answers: Tensor  # (batch, seq) the value a query should return; -100 at a write


def causal_softmax_mixer(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Ordinary causal softmax attention, one head. Shapes (batch, seq, d)."""
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    mask = t.triu(t.ones(scores.shape[-2:], dtype=t.bool, device=q.device), diagonal=1)
    return scores.masked_fill(mask, float("-inf")).softmax(-1) @ v


def retention_mixer(q: Tensor, k: Tensor, v: Tensor, gamma: float = 0.99) -> Tensor:
    """Parallel retention with one decay, followed by a feature-wise norm (RetNet's group norm), one head."""
    seq = q.shape[-2]
    lag = t.arange(seq, device=q.device)[:, None] - t.arange(seq, device=q.device)[None, :]
    decay = t.where(lag >= 0, gamma ** lag.clamp(min=0).float(), t.zeros((), device=q.device))
    out = ((q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1]) * decay) @ v
    return F.layer_norm(out, out.shape[-1:])


class TinyRecallLM(nn.Module):
    """One residual block around a mixer, about 20k parameters: the same for every mixer.

    A position shows a (key, value) pair, so one layer is enough to bind a value to a key.
    """

    def __init__(self, mixer: Callable[[Tensor, Tensor, Tensor], Tensor], d_model: int = 64, seed: int = 0):
        super().__init__()
        t.manual_seed(seed)
        self.mixer, self.d_model = mixer, d_model
        self.key_emb, self.value_emb = nn.Embedding(N_KEYS, d_model), nn.Embedding(N_VALUES + 1, d_model)
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.q, self.k, self.v, self.o = (nn.Linear(d_model, d_model, bias=False) for _ in range(4))
        self.head = nn.Linear(d_model, N_VALUES)

    def forward(self, keys: Tensor, values: Tensor) -> Tensor:
        x = self.key_emb(keys) + self.value_emb(values)
        z = self.norm1(x)
        x = x + self.o(self.mixer(self.q(z), self.k(z), self.v(z)))
        return self.head(self.norm2(x))


def train_recall_lm(
    model: TinyRecallLM, make_batch: Callable[..., RecallBatch], pair_counts=(4, 8, 16, 32, 64), steps: int = 1500,
    batch_size: int = 64, lr: float = 3e-3, seed: int = 0,
) -> list[float]:
    """Train with a random number of pairs at every step, so the model isn't tied to one sequence length."""
    rng = np.random.default_rng(seed)
    opt = t.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = t.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    losses = []
    for step in range(steps):
        batch = make_batch(batch_size, int(rng.choice(pair_counts)), seed=int(rng.integers(1 << 31)))
        logits = model(batch.keys, batch.values)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.answers.flatten(), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
    return losses


def load_rwkv_state_dict() -> tuple[dict[str, Tensor], object]:
    """The released RWKV-4 169M weights (float32 state dict) and the Hugging Face model that holds them."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained("RWKV/rwkv-4-169m-pile", revision=RWKV_REVISION).eval()
    return model.state_dict(), model


def plot_recall_vs_pairs(results: dict[str, np.ndarray], pairs, controls: dict[str, np.ndarray], chance: float, train_max: int) -> None:
    """Recall against the number of stored pairs: mean over seeds with the seed range shaded, controls dashed."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for name, runs in results.items():
        runs = np.asarray(runs)
        ax.plot(pairs, runs.mean(0), marker="o", color=MIXER_COLORS[name], label=name)
        ax.fill_between(pairs, runs.min(0), runs.max(0), color=MIXER_COLORS[name], alpha=0.18)
    for name, runs in controls.items():
        ax.plot(pairs, np.asarray(runs).mean(0), linestyle="--", color=GREY, label=name)
    ax.axhline(chance, color=RED, linestyle=":", label=f"chance ({chance:.3f})")
    ax.axvline(train_max, color=GREY, linewidth=0.8)
    ax.set(xscale="log", xticks=list(pairs), xticklabels=[str(p) for p in pairs], ylim=(0, 1.02), xlabel="key-value pairs written before the queries",
           ylabel="recall at the queries", title="Where does a fixed-size memory run out?")
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_channel_horizons(horizons: dict[int, np.ndarray], title: str) -> None:
    """Histogram of the lag at which each RWKV channel's weight falls below 1%, one line per layer, log lag axis."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.logspace(0, 4, 40)
    cmap = plt.get_cmap("viridis")
    layers = sorted(horizons)
    for i, layer in enumerate(layers):
        ax.hist(np.clip(horizons[layer], 1, 10**4), bins=bins, histtype="step", color=cmap(i / max(len(layers) - 1, 1)), label=f"layer {layer}")
    ax.set(xscale="log", xlabel="lag at which a channel's weight is below 1% (tokens)", ylabel="channels", title=title)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(values: dict[str, float], title: str, ylabel: str, baselines: dict[str, float] | None = None) -> None:
    """One bar per quiz run, with named horizontal baselines."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(list(values), list(values.values()), color=BLUE)
    for name, level in (baselines or {}).items():
        ax.axhline(level, color=RED, linestyle=":", label=name)
    ax.set(title=title, ylabel=ylabel, ylim=(0, 1.05))
    ax.tick_params(axis="x", labelsize=8)
    if baselines:
        ax.legend(frameon=False)
    plt.tight_layout()
    plt.show()


def load_rwkv_tokenizer():
    """The tokenizer that goes with the released RWKV-4 169M weights."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("RWKV/rwkv-4-169m-pile", revision=RWKV_REVISION)
