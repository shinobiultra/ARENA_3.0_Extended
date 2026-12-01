"""Plumbing for [6.1] SAE Variants: the SAE module and its trainer, data loading and plots.

The methods the lesson teaches (the sparsity rules, the loss, the recovery metrics, the loss-recovered splice) are
the learner's own code in the notebook. Everything here is bookkeeping around them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
PILE_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
RELEASED_SAE_REPO = "jbloom/GPT2-Small-SAEs-Reformatted"
RELEASED_SAE_REVISION = "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"

VARIANTS = ("relu_l1", "topk", "batchtopk", "gated", "jumprelu")
LABELS = {"relu_l1": "ReLU-L1", "topk": "TopK", "batchtopk": "BatchTopK", "gated": "Gated", "jumprelu": "JumpReLU"}
COLORS = {"relu_l1": "#1f77b4", "topk": "#ff7f0e", "batchtopk": "#2ca02c", "gated": "#d62728", "jumprelu": "#9467bd"}


# --- planted data -----------------------------------------------------------------------------------------------


class PlantedBatch(NamedTuple):
    """Sparse codes, the activations they make, a binary label for one feature, and the dictionary that mixes them."""

    feature_acts: t.Tensor  # (batch, n_features)
    activations: t.Tensor  # (batch, d_model)
    labels: t.Tensor  # (batch,) bool: is the target feature on?
    dictionary: t.Tensor  # (n_features, d_model)


# --- the three sparsity rules the lesson gives you ----------------------------------------------------------------


def gated_encode(pre_acts: t.Tensor, gate_pre_acts: t.Tensor) -> t.Tensor:
    """Gated SAE (Rajamanoharan et al. 2024): one branch decides whether a feature fires, the other how much."""
    return F.relu(pre_acts) * (gate_pre_acts > 0).to(pre_acts.dtype)


class _Heaviside(t.autograd.Function):
    """A hard step at a learned threshold, with the rectangle-kernel pseudo-gradient from the JumpReLU paper."""

    @staticmethod
    def forward(ctx, values, threshold, bandwidth):
        ctx.save_for_backward(values, threshold)
        ctx.bandwidth = bandwidth
        return (values > threshold).to(values.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        values, threshold = ctx.saved_tensors
        near = ((values - threshold).abs() < ctx.bandwidth / 2).to(values.dtype)
        return t.zeros_like(values), (-(near / ctx.bandwidth) * grad_out).sum(0), None


class _JumpReLU(t.autograd.Function):
    @staticmethod
    def forward(ctx, values, threshold, bandwidth):
        ctx.save_for_backward(values, threshold)
        ctx.bandwidth = bandwidth
        return values * (values > threshold).to(values.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        values, threshold = ctx.saved_tensors
        near = ((values - threshold).abs() < ctx.bandwidth / 2).to(values.dtype)
        grad_values = (values > threshold).to(values.dtype) * grad_out
        return grad_values, (-(threshold / ctx.bandwidth) * near * grad_out).sum(0), None


def jumprelu_encode(pre_acts: t.Tensor, threshold: t.Tensor, bandwidth: float = 0.1) -> t.Tensor:
    """JumpReLU SAE (Rajamanoharan et al. 2024): keep a pre-activation as it is if it clears a learned threshold."""
    return _JumpReLU.apply(F.relu(pre_acts), threshold, bandwidth)


# --- the SAE and its trainer ---------------------------------------------------------------------------------------


class SAEOutput(NamedTuple):
    reconstruction: t.Tensor
    acts: t.Tensor
    pre_acts: t.Tensor
    gate_pre_acts: t.Tensor | None = None
    aux_reconstruction: t.Tensor | None = None
    threshold: t.Tensor | None = None


class SAE(nn.Module):
    """One SAE class for all five variants. `encoders` holds the learner's functions for the three simple rules.

    Parameters are initialised from `init_acts`: decoder rows are centred, normalised activations of random tokens,
    the encoder is their transpose, and `b_dec` is the mean activation.
    """

    def __init__(self, variant: str, init_acts: t.Tensor, d_sae: int, encoders: Mapping[str, Callable], k: int = 2, bandwidth: float = 0.1, threshold_init: float = 0.1, seed: int = 0):
        super().__init__()
        assert variant in VARIANTS, variant
        self.variant, self.k, self.bandwidth, self.encoders = variant, k, bandwidth, dict(encoders)
        generator = t.Generator().manual_seed(seed)
        center = init_acts.mean(0)
        rows = t.randperm(init_acts.shape[0], generator=generator)[:d_sae].to(init_acts.device)
        w_dec = F.normalize(init_acts[rows] - center, dim=-1)
        self.W_dec = nn.Parameter(w_dec)
        self.W_enc = nn.Parameter(w_dec.T.clone())
        self.b_enc = nn.Parameter(t.zeros(d_sae, device=init_acts.device))
        self.b_dec = nn.Parameter(center.clone())
        if variant == "gated":
            self.W_gate = nn.Parameter(w_dec.T.clone())
            self.b_gate = nn.Parameter(t.zeros(d_sae, device=init_acts.device))
        if variant == "jumprelu":
            self.log_threshold = nn.Parameter(t.full((d_sae,), math.log(threshold_init), device=init_acts.device))
        self.register_buffer("batch_threshold", t.zeros(()))  # BatchTopK's inference threshold, tracked while training

    def forward(self, x: t.Tensor) -> SAEOutput:
        centered = x - self.b_dec
        pre = centered @ self.W_enc + self.b_enc
        gate_pre = aux = threshold = None
        if self.variant == "relu_l1":
            acts = self.encoders["relu_l1"](pre)
        elif self.variant == "topk":
            acts = self.encoders["topk"](pre, self.k)
        elif self.variant == "batchtopk":
            if self.training:
                acts = self.encoders["batchtopk"](pre, self.k, None)
                with t.no_grad():
                    kept = acts[acts > 0]
                    if kept.numel():
                        lowest = kept.min()
                        self.batch_threshold.copy_(lowest if self.batch_threshold == 0 else 0.99 * self.batch_threshold + 0.01 * lowest)
            else:
                acts = self.encoders["batchtopk"](pre, self.k, self.batch_threshold)
        elif self.variant == "gated":
            gate_pre = centered @ self.W_gate + self.b_gate
            acts = gated_encode(pre, gate_pre)
            aux = F.relu(gate_pre) @ self.W_dec.detach() + self.b_dec.detach()
        else:
            threshold = self.log_threshold.exp()
            acts = jumprelu_encode(pre, threshold, self.bandwidth)
        return SAEOutput(acts @ self.W_dec + self.b_dec, acts, pre, gate_pre, aux, threshold)

    @t.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))


def sae_loss(variant: str, out: SAEOutput, x: t.Tensor, coefficient: float, simple_loss: Callable, bandwidth: float = 0.1) -> t.Tensor:
    """The training objective. ReLU-L1, TopK and BatchTopK use the learner's `simple_loss`; Gated and JumpReLU have their own."""
    if variant in ("relu_l1", "topk", "batchtopk"):
        return simple_loss(x, out.reconstruction, out.acts, coefficient if variant == "relu_l1" else 0.0)
    mse = F.mse_loss(out.reconstruction, x)
    if variant == "gated":
        return mse + coefficient * F.relu(out.gate_pre_acts).sum(-1).mean() + F.mse_loss(out.aux_reconstruction, x)
    step = _Heaviside.apply(F.relu(out.pre_acts), out.threshold, bandwidth)
    return mse + coefficient * step.sum(-1).mean()


def train_sae(
    sae: SAE,
    data: t.Tensor,
    *,
    simple_loss: Callable,
    coefficient: float = 0.0,
    steps: int = 900,
    batch_size: int = 256,
    lr: float = 0.01,
    seed: int = 0,
    progress: bool = False,
) -> list[float]:
    """Adam, minibatches drawn with replacement, decoder rows renormalised after every step. Returns the loss every 50 steps."""
    from tqdm.auto import tqdm

    sae.train()
    optimizer = t.optim.Adam(sae.parameters(), lr=lr)
    generator = t.Generator(device=data.device).manual_seed(seed)
    losses = []
    for step in tqdm(range(steps), disable=not progress, leave=False):
        batch = data[t.randint(data.shape[0], (batch_size,), generator=generator, device=data.device)]
        loss = sae_loss(sae.variant, sae(batch), batch, coefficient, simple_loss, sae.bandwidth)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        t.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        optimizer.step()
        sae.normalize_decoder()
        if step % 50 == 0 or step == steps - 1:
            losses.append(loss.item())
    sae.eval()
    return losses


@t.no_grad()
def sae_statistics(sae: nn.Module, x: t.Tensor, batch_size: int = 4096) -> dict[str, float]:
    """Held-out L0, squared error and fraction of dead features of an SAE over a large tensor, computed in chunks."""
    l0_sum, error_sum, alive = 0.0, 0.0, None
    for i in range(0, x.shape[0], batch_size):
        chunk = x[i : i + batch_size]
        out = sae(chunk)
        l0_sum += (out.acts > 0).float().sum().item()
        error_sum += F.mse_loss(out.reconstruction, chunk, reduction="sum").item()
        now = (out.acts > 0).any(0)
        alive = now if alive is None else alive | now
    return {"l0": l0_sum / x.shape[0], "mse": error_sum / x.numel(), "dead": (~alive).float().mean().item()}


def roc_auc(scores: t.Tensor, labels: t.Tensor) -> float:
    """Area under the ROC curve for one score per example (ties handled the usual way)."""
    return float(roc_auc_score(labels.cpu().numpy().astype(int), scores.detach().cpu().numpy()))


# --- the released SAE --------------------------------------------------------------------------------------------------


class ReleasedSAE(nn.Module):
    """The ReLU SAE released for GPT-2 Small layer 6 (width 24,576), used as a reference point in Part 5."""

    def __init__(self, hook_name: str = "blocks.6.hook_resid_pre", device: str | t.device = "cpu"):
        super().__init__()
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        path = hf_hub_download(RELEASED_SAE_REPO, f"{hook_name}/sae_weights.safetensors", revision=RELEASED_SAE_REVISION)
        weights = load_file(path)
        for name, value in weights.items():
            self.register_buffer(name, value.to(device))

    def forward(self, x: t.Tensor) -> SAEOutput:
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        acts = F.relu(pre)
        return SAEOutput(acts @ self.W_dec + self.b_dec, acts, pre)


# --- GPT-2 data --------------------------------------------------------------------------------------------------------


def load_pile_tokens(tokenizer, n_sequences: int, context: int = 128, skip: int = 0) -> t.Tensor:
    """`n_sequences` windows of `context` tokens from the pinned pile-10k, each starting with the BOS token."""
    from datasets import load_dataset

    texts = load_dataset("NeelNanda/pile-10k", split="train", revision=PILE_REVISION)["text"]
    rows, seen = [], 0
    for text in texts:
        ids = tokenizer(text, truncation=True, max_length=context - 1)["input_ids"]
        if len(ids) < context - 1:
            continue
        seen += 1
        if seen <= skip:
            continue
        rows.append([tokenizer.bos_token_id, *ids])
        if len(rows) == n_sequences:
            break
    return t.tensor(rows)


# --- plots ---------------------------------------------------------------------------------------------------------------


def plot_toy_signature(runs: Mapping[str, list[dict]], train_mean_mse: float, random_point: dict, true_l0: float, n_features: int) -> None:
    """The lesson's signature figure. `runs[variant]` holds one metrics dict per seed; the first is the featured run."""
    variants = list(runs)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    for v in variants:
        ax.scatter([r["mse"] for r in runs[v]], [r["recovered"] for r in runs[v]], s=28, alpha=0.45, color=COLORS[v])
        ax.scatter(runs[v][0]["mse"], runs[v][0]["recovered"], s=170, color=COLORS[v], edgecolor="black", label=LABELS[v] + " (seed 3 is the large marker)" if v == variants[0] else LABELS[v], zorder=3)
    ax.scatter(random_point["mse"], random_point["recovered"], s=150, marker="X", color="grey", label="random decoder (mean of 10)", zorder=3)
    ax.axvline(train_mean_mse, color="black", ls="--", lw=1.2, label="train-mean baseline")
    ax.set_xscale("log")
    ax.set_xlabel("held-out reconstruction error (MSE, log scale)")
    ax.set_ylabel(f"planted features recovered (of {n_features})")
    ax.set_yticks(range(n_features + 1))
    ax.set_title("Lowest error is not best recovery")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3)

    featured = [runs[v][0] for v in variants]
    x = np.arange(len(variants))
    width = 0.38
    ax = axes[1]
    ax.bar(x - width / 2, [r["auc"] for r in featured], width, color=[COLORS[v] for v in variants], label="feature chosen on train, scored on held-out")
    ax.bar(x + width / 2, [r["shuffled_auc"] for r in featured], width, color="lightgrey", edgecolor="grey", label="the same with shuffled labels (control)")
    ax.axhline(0.5, color="black", ls="--", lw=1)
    ax.set_xticks(x, [LABELS[v] for v in variants], fontsize=8)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("AUC for planted feature 0 (seed 3)")
    ax.set_title("Held-out AUC, and the shuffled-label control")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    ax.bar(x, [r["l0"] for r in featured], color=[COLORS[v] for v in variants])
    ax.axhline(true_l0, color="black", ls="--", lw=1.2, label=f"true L0 of the planted codes ({true_l0:.2f})")
    ax.set_xticks(x, [LABELS[v] for v in variants], fontsize=8)
    ax.set_ylabel("held-out L0 (features on per example, seed 3)")
    ax.set_title("Sparsity of the learned codes")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.show()


def plot_intervention(report: dict[str, dict[str, float]]) -> None:
    """Effect of the learned direction and of an equal-strength orthogonal direction, on steering and on ablation."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    names = list(report)
    x = np.arange(len(names))
    for ax, (key, title) in zip(axes, [("steer", "Steering: add the direction to samples without feature 0"), ("ablate", "Ablation: remove the feature from samples with feature 0")]):
        ax.bar(x - 0.2, [report[n][key] for n in names], 0.4, color=[COLORS[n] for n in names], label="learned decoder row")
        ax.bar(x + 0.2, [report[n][key + "_control"] for n in names], 0.4, color="lightgrey", edgecolor="grey", label="equal-strength orthogonal direction")
        ax.set_xticks(x, [LABELS[n] for n in names], fontsize=8)
        ax.set_ylabel("change in projection onto the true feature 0")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.show()


def plot_consistency(values: dict[str, float], control: float, title: str = "Cross-seed consistency") -> None:
    """Mean best-match cosine between dictionaries trained from different seeds, with a random-dictionary control."""
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    names = list(values)
    ax.bar(range(len(names)), [values[n] for n in names], color=[COLORS[n] for n in names])
    ax.axhline(control, color="black", ls="--", lw=1.2, label="random dictionaries")
    ax.set_xticks(range(len(names)), [LABELS[n] for n in names], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mean best-match cosine")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.show()


def plot_frontier(points: dict[str, dict[str, float]], title: str = "GPT-2 Small, layer 6 residual stream") -> None:
    """L0 against the fraction of cross-entropy loss recovered, one point per SAE."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, p in points.items():
        key = name if name in COLORS else None
        ax.scatter(p["l0"], p["recovered"], s=130, color=COLORS.get(key, "black"), marker="*" if name.startswith("released") else "o", label=LABELS.get(name, name), zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("L0 on held-out text (features on per token, log scale)")
    ax.set_ylabel("cross-entropy loss recovered")
    ax.set_title(title)
    ax.axhline(1.0, color="black", ls="--", lw=1, label="no SAE (1.0)")
    ax.axhline(0.0, color="grey", ls=":", lw=1, label="activations zeroed (0.0)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(q1: Mapping[str, float], q2: Mapping[str, float], q3: Mapping[str, float], q4: Mapping[str, float], q5: Mapping[str, float]) -> None:
    """One panel per quiz question with its key runs."""
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.8))
    titles = ["Q1: TopK, k = 1: features recovered (of 8)", "Q2: cross-seed consistency, noise 0.1", "Q3: ReLU-L1 recovery, 12 features, width 8", "Q4: GPT-2 loss recovered", "Q5: layer 2: loss recovered at L0 = k"]
    for ax, data, title in zip(axes, [q1, q2, q3, q4, q5], titles):
        names, values = list(data), list(data.values())
        colors = [COLORS.get(n, "#7f7f7f") for n in names]
        ax.bar(range(len(names)), values, color=colors)
        ax.set_xticks(range(len(names)), [LABELS.get(n, n) for n in names], fontsize=7, rotation=15)
        ax.set_title(title, fontsize=8.5)
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.show()
