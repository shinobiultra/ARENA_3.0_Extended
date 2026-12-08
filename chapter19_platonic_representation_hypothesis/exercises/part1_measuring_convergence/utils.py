"""Plumbing for [19.1] Measuring Convergence: the toy worlds we measure, and the figures.

Nothing here is a method: the measuring tools (CKA, mutual neighbours, the permutation null) are what you write in
the lesson. Every world is generated from a seed on the CPU, so the numbers in the lesson are reproducible.
"""

from __future__ import annotations

from bisect import bisect_right

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor

N_ITEMS = 1024  # examples in every world of Parts 1 and 3, and in the width sweep
WIDTHS = (16, 64, 256, 1024, 4096, 16384)


def make_generator(seed: int) -> t.Generator:
    """A CPU random generator with a fixed seed."""
    return t.Generator().manual_seed(seed)


def random_rotation(dim: int, generator: t.Generator) -> Tensor:
    """A random orthogonal `[dim, dim]` matrix (QR of a Gaussian matrix, with the signs fixed)."""
    q, r = t.linalg.qr(t.randn(dim, dim, generator=generator, dtype=t.float64))
    return (q * t.sign(t.diag(r))).float()


def noise_pair(n: int, d: int, generator: t.Generator) -> tuple[Tensor, Tensor]:
    """Two independent Gaussian matrices `[n, d]`: two 'models' that share nothing."""
    return t.randn(n, d, generator=generator), t.randn(n, d, generator=generator)


def cluster_world(n: int, clusters: int, dim: int, generator: t.Generator, centre_scale: float = 3.0) -> tuple[Tensor, Tensor]:
    """`n` points in `clusters` Gaussian blobs of unit spread, with centres `centre_scale` apart; returns points and labels."""
    centres = centre_scale * t.randn(clusters, dim, generator=generator)
    labels = t.randint(0, clusters, (n,), generator=generator)
    return centres[labels] + t.randn(n, dim, generator=generator), labels


def rotated_organism(seed: int = 0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The rotation organism: 1,024 points in 10 clusters in 64 dimensions, and the same points in rotated coordinates.

    Returns `X`, `Y = X @ R`, the rotation `R` and the cluster labels.
    """
    generator = make_generator(seed)
    X, labels = cluster_world(N_ITEMS, 10, 64, generator)
    R = random_rotation(64, generator)
    return X, X @ R, R, labels


def shuffle_rows(Y: Tensor, fraction: float, generator: t.Generator) -> Tensor:
    """`Y` with a random `fraction` of its rows moved to other positions (a cyclic shift among the chosen rows)."""
    n = len(Y)
    chosen = t.randperm(n, generator=generator)[: round(fraction * n)]
    shuffled = Y.clone()
    shuffled[chosen] = Y[chosen.roll(1)]
    return shuffled


def layer_stacks(n: int, width: int, layers: int, signal: float, generator: t.Generator) -> tuple[Tensor, Tensor]:
    """Two models' layers, shaped like a residual stream: `[layers, n, width]` each.

    Both models see the same 8-dimensional hidden variable per example, scaled by `signal` and projected to `width`
    by a matrix of their own, plus private noise. Each later layer is the previous one plus a little fresh noise, so
    neighbouring layers are highly correlated. With `signal = 0` the two models share nothing at all.
    """
    hidden = t.randn(n, 8, generator=generator)
    stacks = []
    for _ in range(2):
        projection = t.randn(8, width, generator=generator)
        state = signal * hidden @ projection + t.randn(n, width, generator=generator)
        out = [state]
        for _ in range(layers - 1):
            state = state + 0.5 * t.randn(n, width, generator=generator)
            out.append(state)
        stacks.append(t.stack(out))
    return stacks[0], stacks[1]


def local_global_worlds(seed: int = 0) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Part 3's two altered copies of one world of 8 clusters x 128 points in 32 dimensions.

    `X` is the original. `Ya` keeps every point's neighbours but moves and rescales the clusters (same local
    structure, new global layout). `Yb` keeps the cluster layout but redraws every point's position inside its
    cluster (same global layout, new neighbours). Returns `X`, `Ya`, `Yb` and the cluster labels.
    """
    generator = make_generator(seed)
    centres = 4 * t.randn(8, 32, generator=generator)
    labels = t.arange(8).repeat_interleave(128)
    offsets = t.randn(len(labels), 32, generator=generator)
    X = centres[labels] + offsets
    scales = t.tensor([0.2, 1.0, 3.0])[t.randint(0, 3, (8,), generator=generator)][labels, None]
    Ya = 4 * t.randn(8, 32, generator=generator)[labels] + offsets * scales
    Yb = centres[labels] + t.randn(len(labels), 32, generator=generator)
    return X, Ya, Yb, labels


def interval_of(value: float, edges: list[float]) -> str:
    """Which of five intervals (a to e) a measured value falls in, given the four edges between them."""
    return "abcde"[bisect_right(edges, value)]


def spread_summary(values: list[float]) -> str:
    """'mean (min to max)' of a few repeated runs, for the quiz reveals."""
    return f"{np.mean(values):.3f} ({min(values):.3f} to {max(values):.3f})"


# ----------------------------------------------------------------------------------------------- figures


def plot_gram_matrices(X: Tensor, Y: Tensor, Y_shuffled: Tensor, labels: Tensor) -> None:
    """Part 1's picture: the Gram matrix (n x n similarities) of X, of its rotated copy and of a row-shuffled copy.

    Rows are sorted by cluster, so a cluster shows up as a bright block on the diagonal.
    """
    order = labels.argsort()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (title, M) in zip(axes, [("X", X), ("X rotated: Y = X R", Y), ("Y with its rows shuffled", Y_shuffled)]):
        ax.imshow((M @ M.T)[order][:, order].numpy(), cmap="viridis")
        ax.set(title=f"Gram matrix of {title}", xlabel="example (sorted by cluster)", ylabel="example (sorted by cluster)")
    fig.suptitle("A representation is the table of similarities between its examples")
    fig.tight_layout()
    plt.show()


def plot_layer_search(layers: list[int], raw: list[float], right_band: list[float], single_band: list[float], title: str) -> None:
    """Part 2's picture: the raw maximum over layer pairs against the 95th percentile of each null, by number of layers."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(layers, raw, "o-", color="C3", label="raw maximum over layer pairs")
    ax.plot(layers, right_band, "s--", color="C0", label="95% of the null of the maximum (one shared permutation)")
    ax.plot(layers, single_band, "^:", color="C2", label="95% of a single-pair null (wrong)")
    ax.set(title=title, xlabel="layers per model", ylabel="mutual k-NN (k = 10)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_signature(sweep: dict[str, list[float]], X: Tensor, Ya: Tensor, Yb: Tensor, edge_sets: dict[str, set], layout: Tensor) -> None:
    """The lesson's signature figure: noise 'alignment' against width, beside the local/global edge pictures.

    `sweep` holds the width sweep (keys 'biased', 'biased_shuffled', 'debiased', 'debiased_true', 'mnn', 'chance').
    `edge_sets` maps 'X', 'Ya', 'Yb' to the edges of that world's minimum spanning tree; `layout` is a 2-D
    position for each example (the same for every picture), so the pictures differ only in which edges are drawn.
    """
    fig = plt.figure(figsize=(15, 4.6))
    grid = fig.add_gridspec(1, 4, width_ratios=[1.5, 1, 1, 1])
    ax = fig.add_subplot(grid[0])
    widths = list(WIDTHS)
    ax.semilogx(widths, sweep["biased"], "o-", color="C3", label="biased CKA, independent noise")
    ax.semilogx(widths, [d / (d + N_ITEMS) for d in widths], ":", color="C3", label="d / (d + n)")
    ax.semilogx(widths, sweep["biased_shuffled"], "x--", color="C1", label="biased CKA, true pair with shuffled rows (control)")
    ax.semilogx(widths, sweep["debiased"], "s-", color="C0", label="debiased CKA, independent noise")
    ax.semilogx(widths, sweep["debiased_true"], "D-", color="C4", label="debiased CKA, a rotated copy (should be 1)")
    ax.semilogx(widths, sweep["mnn"], "^-", color="C2", label="mutual k-NN, independent noise")
    ax.axhline(sweep["chance"][0], color="gray", linestyle="--", label="chance level of mutual k-NN, k / (n - 1)")
    ax.set(title="Unrelated noise, n = 1,024 examples", xlabel="width d (columns)", ylabel="similarity score")
    ax.legend(fontsize=7, loc="center left")
    names = {"X": "X's tree", "Ya": "(a) same neighbours, new layout: Y's tree", "Yb": "(b) same layout, new neighbours: Y's tree"}
    for i, key in enumerate(["X", "Ya", "Yb"], start=1):
        ax = fig.add_subplot(grid[i])
        ax.scatter(layout[:, 0], layout[:, 1], s=3, color="gray", alpha=0.5)
        for a, b in sorted(edge_sets[key]):
            shared = key == "X" or (a, b) in edge_sets["X"]
            ax.plot(layout[[a, b], 0], layout[[a, b], 1], color="C0" if shared else "C3", linewidth=0.5 if shared else 0.8)
        ax.set(title=names[key], xticks=[], yticks=[])
    fig.suptitle("Blue edges are in both trees, red edges only in Y's. A layout from X's own coordinates is drawn each time.", fontsize=10)
    fig.tight_layout()
    plt.show()


def plot_quiz_runs(q1: dict, q2: dict, q3: dict, q4: dict) -> None:
    """The quiz figure: one panel per question, every run that produced a key (each value is a list over seeds)."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (title, runs, ylabel) in zip(
        axes,
        [
            ("Q1: biased CKA on noise, n = d = 4,096", q1, "CKA"),
            ("Q2: rotated copy, half the rows shuffled", q2, "mutual k-NN"),
            ("Q3: 36 layers, no signal, single-pair null", q3, "false-positive rate at 0.05"),
            ("Q4: debiased CKA on noise, n = 256", q4, "CKA"),
        ],
    ):
        for i, (name, values) in enumerate(runs.items()):
            ax.scatter([i] * len(values), values, color=f"C{i}", label=name, alpha=0.8)
        ax.set(title=title, ylabel=ylabel, xticks=range(len(runs)), xticklabels=list(runs), xlim=(-0.5, len(runs) - 0.5))
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    plt.show()
