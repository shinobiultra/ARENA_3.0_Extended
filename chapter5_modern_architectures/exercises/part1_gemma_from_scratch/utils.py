"""Plumbing for [5.1] Gemma from Scratch: Hugging Face traces and plots. None of the method lives here."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch as t

FLOOR = 1e-9  # exact zeros are drawn here on the log axis


def capture_hf_trace(hf_model, input_ids) -> dict[str, t.Tensor]:
    """Record Hugging Face's Gemma 3 at the same stages as `capture_gemma_trace`: embed, layer_i, final_norm, logits."""
    trace: dict[str, t.Tensor] = {}
    inner = hf_model.model
    handles = [inner.embed_tokens.register_forward_hook(lambda m, i, o: trace.__setitem__("embed", o.detach()))]
    for index, layer in enumerate(inner.layers):

        def hook(module, inputs, output, index=index):
            trace[f"layer_{index}"] = (output[0] if isinstance(output, tuple) else output).detach()

        handles.append(layer.register_forward_hook(hook))
    handles.append(inner.norm.register_forward_hook(lambda m, i, o: trace.__setitem__("final_norm", o.detach())))
    handles.append(hf_model.lm_head.register_forward_hook(lambda m, i, o: trace.__setitem__("logits", o.detach())))
    try:
        hf_model(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return trace


def plot_divergence(errors_by_name: dict[str, dict[str, float]], title: str, ylabel: str, baseline: str | None = None) -> None:
    """One line per model variant: relative error at every stage, on a log axis. Exact zeros sit on the floor."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    stages = list(next(iter(errors_by_name.values())))
    x = np.arange(len(stages))
    for name, errors in errors_by_name.items():
        y = np.array([max(errors[s], FLOOR) for s in stages])
        is_base = name == baseline
        ax.plot(x, y, marker="o" if not is_base else "s", lw=3 if is_base else 1.6, color="black" if is_base else None, label=name, zorder=5 if is_base else 3)
    ax.axhline(1e-3, color="grey", ls=":", lw=1)
    ax.text(len(stages) - 0.6, 1.3e-3, "divergence tolerance", ha="right", va="bottom", color="grey", fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(x, [s.replace("layer_", "L").replace("final_norm", "final\nnorm") for s in stages], rotation=0, fontsize=8)
    ax.set_xlabel("stage (embed, each layer, final norm, logits)")
    ax.set_ylabel(ylabel + f"\n(exact zero drawn at {FLOOR:.0e})")
    ax.set_title(title)
    ax.legend(fontsize=9, loc="center right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(q1, q2, q3, q4, q5) -> None:
    """One panel per quiz question with its key runs."""
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    titles = ["Q1: logit error, float32", "Q2: logit error, float32 vs bfloat16", "Q3: top-1 changes (of 100)", "Q4: wrong-GQA-order logit error", "Q5: top-1 kept vs changed (of 100)"]
    for ax, data, title in zip(axes, [q1, q2, q3, q4, q5], titles):
        names, values = list(data), list(data.values())
        ax.bar(names, values, color=["#4c78a8", "#f58518"][: len(names)])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:.1e}" if v < 0.01 and v > 0 else f"{v:.3g}", ha="center", va="bottom", fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-6, 1e-3)
    axes[0].set_ylabel("largest |difference|")
    axes[2].set_ylabel("positions")
    plt.tight_layout()
    plt.show()


def plot_sink_runs(runs: dict[str, t.Tensor]) -> None:
    """Mean attention to position 0, per layer (mean over heads) and as a per-head heatmap for the first and last run."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    for name, matrix in runs.items():
        axes[0].plot(range(matrix.shape[0]), matrix.mean(1), marker="o", label=name)
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("mean attention to position 0")
    axes[0].set_title("Attention sink strength by layer (mean over heads)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    base = next(iter(runs.values()))
    image = axes[1].imshow(base, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    axes[1].set_xlabel("head")
    axes[1].set_ylabel("layer")
    axes[1].set_title("Nothing removed: each head")
    fig.colorbar(image, ax=axes[1])
    plt.tight_layout()
    plt.show()
