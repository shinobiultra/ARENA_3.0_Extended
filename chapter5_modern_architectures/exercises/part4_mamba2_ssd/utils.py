"""Plumbing for 5.4: the released checkpoint, Transformers' reference model and scan, a bootstrap, and the plots."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
import transformers
from hf_mamba_cpu import route_cpu_mamba_ops_to_torch

MODEL_ID = "state-spaces/mamba2-130m"
REVISION = "3a5aea0c25d0fb43cc360e2c2aac82c26e3eed49"
LOG_CHANCE = -10.8  # log(1 / 50,288): the log-prob of a uniform guess over the vocabulary

BLUE, RED, GREEN, GREY, ORANGE = "#2a6f97", "#d1495b", "#2a9d8f", "#8d99ae", "#e08e2b"


# ---------------------------------------------------------------- the released model


def load_released_state_dict() -> dict[str, t.Tensor]:
    """The 219 tensors of mamba2-130m in float32 (about 0.5 GB, downloaded once)."""
    from huggingface_hub import snapshot_download

    folder = snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=["config.json", "pytorch_model.bin"])
    released = t.load(Path(folder) / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
    # The only name that differs from Transformers' (and our) modules is the embedding.
    return {name.replace("backbone.embedding.", "backbone.embeddings."): value.float() for name, value in released.items()}


def load_reference_model() -> t.nn.Module:
    """Transformers' own Mamba-2 with the released weights, on the CPU, ready for inference."""
    transformers.logging.set_verbosity_error()
    route_cpu_mamba_ops_to_torch()  # CPU tensors must not reach the CUDA-only kernels
    config = transformers.Mamba2Config(
        vocab_size=50288, hidden_size=768, num_hidden_layers=24, expand=2, num_heads=24, head_dim=64, state_size=128,
        n_groups=1, conv_kernel=4, chunk_size=32, tie_word_embeddings=True, residual_in_fp32=True, use_bias=False,
        use_conv_bias=True,
    )
    with t.device("meta"):
        model = transformers.Mamba2ForCausalLM(config)
    model.load_state_dict(load_released_state_dict(), strict=True, assign=True)
    return model.requires_grad_(False).eval()


def reference_scan(
    X: t.Tensor, log_decay: t.Tensor, B: t.Tensor, C: t.Tensor, chunk_size: int
) -> tuple[t.Tensor, t.Tensor]:
    """Transformers' scan on our arguments: (outputs [batch, seq, heads, head_dim], final state [batch, heads, head_dim, state])."""
    from transformers.models.mamba2.modeling_mamba2 import mamba2_chunk_scan

    transformers.logging.set_verbosity_error()
    route_cpu_mamba_ops_to_torch()
    dt = -log_decay.float()  # Transformers multiplies X and A by dt itself, so divide X by it and pass A = -1
    outputs, state = mamba2_chunk_scan(
        X.float() / dt[..., None], dt, -t.ones(X.shape[2]), B.float()[:, :, None], C.float()[:, :, None],
        chunk_size=chunk_size, return_final_states=True,
    )
    return outputs, state


# ---------------------------------------------------------------- timing, step sizes and statistics


def random_ssd_inputs(seq: int, heads: int = 8, head_dim: int = 32, state: int = 64, seed: int = 0) -> tuple[t.Tensor, ...]:
    """Random X, log_decay, B and C for one sequence, in float32."""
    generator = t.Generator().manual_seed(seed)
    X = t.randn(1, seq, heads, head_dim, generator=generator)
    log_decay = -0.3 * t.rand(1, seq, heads, generator=generator)
    B, C = t.randn(2, 1, seq, state, generator=generator)
    return X, log_decay, B, C


def cpu_ms(function: Callable, *args) -> float:
    """CPU time of the cheapest of five calls, in milliseconds, summed over threads. Unlike wall time, it hardly depends on
    what else the machine is doing."""
    times = []
    for _ in range(5):
        start = time.process_time()
        function(*args)
        times.append(1000 * (time.process_time() - start))
    return min(times)


def steps_and_survival(model: t.nn.Module, layers: Sequence[int], tokens: t.Tensor, period: int) -> tuple[list[float], float]:
    """For sequences "first copy, filler, second copy" and averaged over `layers`: the mean step size in each of the three
    parts (without their first five tokens), and how much of the first copy the filler's fades leave in the 12 slowest heads."""
    steps, survival = [], []
    for layer, hidden in enumerate(model.residuals(tokens)):
        if layer in layers:
            block = model.backbone.layers[layer]
            inputs = block.mixer.scan_inputs(block.norm(hidden))
            parts = inputs.dt.split([period, tokens.shape[1] - 2 * period, period], dim=1)
            steps.append(t.stack([part[:, 5:].mean() for part in parts]))
            left = inputs.log_decay[:, period:-period].sum(dim=1).exp().mean(dim=0)
            survival.append(left.topk(12).values.mean())
    return t.stack(steps).mean(dim=0).tolist(), float(t.stack(survival).mean())


def bootstrap_interval(values: t.Tensor, n_resamples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of `values` (one number per sequence) with a 95% bootstrap interval over sequences."""
    generator = t.Generator().manual_seed(seed)
    picks = t.randint(len(values), (n_resamples, len(values)), generator=generator)
    means = values.double()[picks].mean(dim=1)
    low, high = t.quantile(means, t.tensor([0.025, 0.975], dtype=t.float64)).tolist()
    return float(values.mean()), low, high


# ---------------------------------------------------------------- plots


def _tidy(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)


def plot_copying(curves: dict[str, t.Tensor], period: int) -> None:
    """Log-prob of every token of ONE sequence per condition: the raw data, no averaging."""
    figure, axis = plt.subplots(figsize=(10, 4))
    for (name, values), color in zip(curves.items(), (BLUE, ORANGE)):
        axis.plot(range(1, len(values) + 1), values, "o-", ms=3.5, lw=1.2, color=color, label=name)
    axis.axvline(period - 0.5, color="black", ls=":", lw=1)
    axis.axhline(LOG_CHANCE, color=GREY, ls="--", lw=1, label="uniform guess")
    axis.set(xlabel="position of the token being predicted", ylabel="log-prob of the actual token",
             title=f"mamba2-130m on one random sequence (dotted line: position {period})")
    axis.legend(frameon=False)
    _tidy(axis)
    plt.tight_layout()
    plt.show()


def plot_second_copy(curves: dict[str, t.Tensor], title: str) -> None:
    """Log-prob of every token of the second copy of ONE sequence, one curve per version of the run."""
    figure, axis = plt.subplots(figsize=(10, 3.6))
    for (name, values), color in zip(curves.items(), (BLUE, RED)):
        axis.plot(range(1, len(values) + 1), values, "o-", ms=3.5, lw=1.2, color=color, label=name)
    axis.axhline(LOG_CHANCE, color=GREY, ls="--", lw=1, label="uniform guess")
    axis.set(xlabel="which of the forty tokens", ylabel="log-prob in the second copy", title=title)
    axis.legend(frameon=False)
    _tidy(axis)
    plt.tight_layout()
    plt.show()


def plot_pokes(pokes: dict[int, dict[str, t.Tensor]], source: int) -> None:
    """Size of the change at every position after one position's input to one layer is erased."""
    figure, axes = plt.subplots(len(pokes), 1, figsize=(10, 2.7 * len(pokes)), sharex=True, squeeze=False)
    for axis, (layer, curves) in zip(axes[:, 0], pokes.items()):
        for (name, values), color in zip(curves.items(), (BLUE, ORANGE)):
            axis.plot(values, "o-", ms=3.5, lw=1.2, color=color, label=name)
        axis.axvline(source, color="black", ls=":", lw=1)
        axis.set(ylabel="change / usual size", title=f"layer {layer}: position {source} erased (dotted line)")
        axis.legend(frameon=False)
        _tidy(axis)
    axes[-1, 0].set_xlabel("position in the sequence")
    plt.tight_layout()
    plt.show()


def plot_chunk_times(chunk_sizes: Sequence[int], chunked_ms: Sequence[float], recurrent_ms: float, matrix_ms: float) -> None:
    """Wall time of the chunked schedule against chunk size, with the two pure schedules as reference lines."""
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.plot(chunk_sizes, chunked_ms, "o-", color=GREEN, label="chunked")
    axis.axhline(recurrent_ms, color=RED, ls="--", label="recurrence, one token at a time")
    axis.axhline(matrix_ms, color=BLUE, ls=":", lw=2, label="full matrix")
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xticks(chunk_sizes, [str(size) for size in chunk_sizes])
    axis.set(xlabel=f"chunk size (sequence length {chunk_sizes[-1]})", ylabel="CPU milliseconds (best of 5)",
             title="One operator, three schedules: the work on this CPU")
    axis.legend(frameon=False)
    _tidy(axis)
    plt.tight_layout()
    plt.show()


def show_matrix(axis: plt.Axes, matrix: t.Tensor, title: str, vmax: float | None = None):
    """One |M| heatmap: rows are the reading position, columns the written position."""
    values = matrix.abs()
    image = axis.imshow(values, cmap="magma", vmin=0, vmax=vmax or float(values.quantile(0.995)))
    axis.set(title=title, xlabel="written position s", ylabel="reading position t")
    return image


def plot_matrices(panels: dict[str, t.Tensor]) -> None:
    """A row of |M| heatmaps, each on its own color scale (rows of an SSD matrix don't sum to 1)."""
    figure, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.4), squeeze=False)
    for axis, (title, matrix) in zip(axes[0], panels.items()):
        show_matrix(axis, matrix, title)
    plt.tight_layout()
    plt.show()


def plot_offset_scores(panels: dict[str, t.Tensor], offsets: dict[str, Sequence[int]]) -> None:
    """Heatmaps of layer (row) against how far back the diagonal lies (column)."""
    figure, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 6), squeeze=False, sharey=True)
    for axis, (title, scores) in zip(axes[0], panels.items()):
        image = axis.imshow(scores, cmap="RdBu_r", vmin=-5, vmax=5, aspect="auto")
        axis.set_xticks(range(scores.shape[1]), offsets[title])
        axis.set_yticks(range(scores.shape[0]))
        axis.set(title=title, xlabel="tokens back")
    axes[0, 0].set_ylabel("layer")
    figure.colorbar(image, ax=axes[0].tolist(), label="score (standard deviations)", shrink=0.7)
    plt.show()


def plot_impulse(curves: dict[str, t.Tensor], source: int, title: str) -> None:
    """Signed response to one nudge: the prediction, the measurement, and the measurement with the state erased."""
    figure, axis = plt.subplots(figsize=(10, 4))
    axis.axhline(0, color=GREY, lw=0.8)
    axis.plot(curves["predicted"], "-", color=BLUE, lw=1.6, label="predicted: column s of M")
    axis.plot(curves["measured"], "o", color="black", ms=3.5, label="measured")
    axis.plot(curves["cut"], "x", color=RED, ms=4.5, label="measured, state erased at the join")
    axis.axvline(source, color="black", ls=":", lw=1)
    axis.set(title=title, xlabel="reading position t", ylabel="response per unit written")
    axis.legend(frameon=False, fontsize=8)
    _tidy(axis)
    plt.tight_layout()
    plt.show()


def plot_candidates(rows: dict[str, list[tuple[t.Tensor, t.Tensor]]], columns: Sequence[str]) -> None:
    """One row per edit, one column per candidate token: the mean log-prob, and for each row's favourite how often it is the
    model's top guess. Every entry of `rows` holds (log-probs, is it the top guess) per candidate."""
    log_probs = t.tensor([[float(values.mean()) for values, _ in row] for row in rows.values()])
    top = t.tensor([[float(is_top.float().mean()) for _, is_top in row] for row in rows.values()])
    figure, axis = plt.subplots(figsize=(10.5, 0.75 * len(rows) + 1.6))
    image = axis.imshow(log_probs, cmap="viridis", vmin=-17, vmax=0, aspect="auto")
    for y in range(len(rows)):
        for x in range(len(columns)):
            best = x == int(log_probs[y].argmax())
            text = f"{log_probs[y, x]:.2f}" + (f"\ntop guess {top[y, x]:.0%}" if best else "")
            axis.text(x, y, text, ha="center", va="center", color="black" if log_probs[y, x] > -6 else "white",
                      fontweight="bold" if best else "normal")
    axis.set_xticks(range(len(columns)), columns)
    axis.set_yticks(range(len(rows)), list(rows))
    axis.set_title("Move the keys, and the favourite moves with them (mean log-prob of each candidate)")
    figure.colorbar(image, ax=axis, fraction=0.04, label="0 = certain")
    figure.text(0.01, 0.01, "* partly another effect: with the keys moved back, a reader also matches its own key", fontsize=8)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    plt.show()


def plot_knockouts(damage: dict[str, list[tuple[float, float, float]]], scores: t.Tensor) -> None:
    """Per layer: the detector's score (top) and the change in the copy score after each edit, with 95% intervals (bottom)."""
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=(1, 2))
    layers = range(len(scores))
    top.bar(layers, scores, color=GREY)
    top.set(ylabel="diagonal score", title="Which layers have the diagonal, and which layers' diagonal is used")
    for (name, rows), color, shift in zip(damage.items(), (RED, GREEN), (-0.2, 0.2)):
        mean, low, high = t.tensor(rows).T
        places = [layer + shift for layer in layers]
        bottom.bar(places, mean, width=0.4, color=color, label=name)
        bottom.vlines(places, low, high, color="black", lw=1)
    bottom.axhline(0, color="black", lw=0.8)
    bottom.set_xticks(layers)
    bottom.set(xlabel="layer edited", ylabel="change in mean log-prob\nof the second copy")
    bottom.legend(frameon=False, loc="lower right")
    for axis in (top, bottom):
        _tidy(axis)
    plt.tight_layout()
    plt.show()


def plot_gaps(
    gaps: Sequence[int], by_filler: dict[str, list[tuple[float, float, float]]],
    cells: dict[str, tuple[float, float, float]], gap: int,
) -> None:
    """Left: copy score against the gap, per filler. Right: the edited versions of the longest random gap."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 4.6), width_ratios=(1, 1.4))
    for (name, rows), color in zip(by_filler.items(), (RED, BLUE)):
        mean, low, high = t.tensor(rows).T
        left.plot(range(len(gaps)), mean, "o-", color=color, label=name)
        left.fill_between(range(len(gaps)), low, high, color=color, alpha=0.18)
    left.set_xticks(range(len(gaps)), [str(size) for size in gaps])
    left.set(xlabel="tokens between the two copies", ylabel="mean log-prob in the second copy", title="Same distance, different filler")
    left.legend(frameon=False)
    stats = t.tensor(list(cells.values()))
    right.bar(range(len(cells)), stats[:, 0], color=[RED, ORANGE, GREEN, BLUE, GREEN, ORANGE][: len(cells)], width=0.6)
    right.vlines(range(len(cells)), stats[:, 1], stats[:, 2], color="black", lw=1)
    right.set_xticks(range(len(cells)), list(cells))
    right.set(ylabel="mean log-prob in the second copy", title=f"{gap} random tokens in the gap: which part of the state is changed")
    for axis in (left, right):
        _tidy(axis)
    plt.tight_layout()
    plt.show()


def plot_quiz_runs(groups: dict[str, dict[str, float]]) -> None:
    """One panel per quiz question: the numbers its answer was read from."""
    figure, axes = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4))
    for axis, (title, values) in zip(axes, groups.items()):
        axis.bar(range(len(values)), list(values.values()), color=GREEN, width=0.6)
        axis.set_xticks(range(len(values)), list(values), fontsize=8)
        axis.set_title(title, fontsize=10)
        axis.axhline(0, color="black", lw=0.8)
        _tidy(axis)
    axes[0].set_ylabel("fraction / mean log-prob")
    plt.tight_layout()
    plt.show()
