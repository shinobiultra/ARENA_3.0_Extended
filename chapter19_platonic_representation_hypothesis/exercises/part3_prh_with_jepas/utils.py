"""Plumbing for [19.3] Proving and Improving the PRH with JEPAs: the finite worlds we build observers for, and the figures.

Nothing here is a method: the spectral embedding, the needle, the patch and the bound are what you write in the lesson.
Every world is a *positive-pair table* `Pi`: a symmetric, non-negative `[S, S]` float64 tensor whose entries sum to 1,
where `Pi[z, z']` is the probability that houses `z` and `z'` are drawn as a positive pair. Its row sums are the
world's marginal `p`. All randomness comes from seeded CPU generators, so the numbers are reproducible.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from torch import Tensor

N_STATES = 24  # four groups of six houses, in a loop A - B - C - D - A
N_GROUPS = 4
GROUPS = "ABCD"
NEIGHBOUR, OPPOSITE = 0.1, 0.05  # weight of a pair in neighbouring and in opposite groups (1 inside a group)
WIDE_TILT, NARROW_TILT, TIED_TILT = 0.25, 0.01, 0.0


def make_generator(seed: int) -> t.Generator:
    """A CPU random generator with a fixed seed."""
    return t.Generator().manual_seed(seed)


def group_of_state(n_states: int = N_STATES, n_groups: int = N_GROUPS) -> Tensor:
    """`[S]` group index of each house: consecutive blocks of equal size (houses 0-5 are group 0 = A, and so on)."""
    return t.arange(n_states) // (n_states // n_groups)


def ring_world(tilt: float, n_states: int = N_STATES) -> Tensor:
    """The 24-house world: four groups of six houses around a ring.

    Two different houses in one group are positives with weight 1. Houses in groups A-B or C-D are positives with weight
    `0.1 * (1 + tilt)`, in B-C or D-A with weight `0.1 * (1 - tilt)`, in the opposite groups A-C or B-D with weight 0.05.
    A house is never paired with itself. Every house has the same marginal (1/24) whatever the tilt.
    """
    g = group_of_state(n_states)
    strong, weak = NEIGHBOUR * (1 + tilt), NEIGHBOUR * (1 - tilt)
    between = t.tensor(
        [[1, strong, OPPOSITE, weak], [strong, 1, weak, OPPOSITE], [OPPOSITE, weak, 1, strong], [weak, OPPOSITE, strong, 1]],
        dtype=t.float64,
    )
    W = between[g][:, g].clone()
    W.fill_diagonal_(0.0)
    return W / W.sum()


def two_splits(n_states: int = N_STATES) -> Tensor:
    """`[S, 2]`: column 0 is +1 on groups A, B and -1 on C, D. Column 1 is +1 on D, A and -1 on B, C."""
    g = group_of_state(n_states)
    signs = t.tensor([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=t.float64)
    return signs[g]


def group_shares(Pi: Tensor) -> Tensor:
    """`[4, 4]`: the share of all ordered pairs with the first house in one group and the second in another."""
    member = t.nn.functional.one_hot(group_of_state(Pi.shape[0])).to(Pi.dtype)
    return member.T @ Pi @ member


def add_links(Pi: Tensor, change: Tensor) -> Tensor:
    """Add a `[4, 4]` table of group shares to `Pi`, spread evenly over the pairs of houses (use zeros on the diagonal)."""
    g = group_of_state(Pi.shape[0])
    size = Pi.shape[0] // N_GROUPS
    return Pi + change.to(Pi.dtype)[g][:, g] / size**2


def push_arrow_up(Pi: Tensor, distance: float) -> Tensor:
    """Turn A-C pairs into B-D pairs until the tip of the count arrow has moved straight up by `distance`.

    Every house keeps its marginal, so A and C get more pairs inside the group, and B and D get fewer.
    """
    g = group_of_state(Pi.shape[0])
    size = Pi.shape[0] // N_GROUPS
    A, B, C, D = range(4)
    change = t.zeros(4, 4, dtype=Pi.dtype)
    change[A, C] = change[C, A] = change[B, B] = change[D, D] = -distance / 8
    change[B, D] = change[D, B] = change[A, A] = change[C, C] = distance / 8
    inside = g[:, None] == g[None, :]
    per_pair = change[g][:, g] / t.where(inside, size * (size - 1), size**2)
    return Pi + per_pair.fill_diagonal_(0)  # a house is never paired with itself


def fit_marginal(W: Tensor, p: Tensor, iters: int = 5000) -> Tensor:
    """Rescale a symmetric non-negative matrix `W` to `x_i W_ij x_j` with row sums `p` (symmetric Sinkhorn)."""
    x = t.ones_like(p)
    for _ in range(iters):
        x_new = t.sqrt(x * p / (W @ x))
        done = float((x_new / x - 1).abs().max()) < 1e-15
        x = x_new
        if done:
            break
    return x[:, None] * W * x[None, :]


def sample_pairs(Pi: Tensor, n_pairs: int, seed: int) -> Tensor:
    """The pair table of an observer who has seen `n_pairs` pairs drawn from `Pi`.

    Count how often each unordered pair of houses came up, write the counts as a symmetric table, and rescale rows and
    columns so that every house has the marginal it has in `Pi` (Eq. 3 compares tables with one marginal).
    """
    return _table_from_counts(_pair_counts(Pi, n_pairs, seed), Pi)


def sample_overlapping_pairs(Pi: Tensor, n_shared: int, n_own: int, seed: int) -> tuple[Tensor, Tensor]:
    """The tables of two observers who share `n_shared` pairs. Each also has `n_own` pairs that the other hasn't seen."""
    shared = _pair_counts(Pi, n_shared, seed)
    first, second = (_table_from_counts(shared + _pair_counts(Pi, n_own, 10_000 * i + seed), Pi) for i in (1, 2))
    return first, second


def _pair_counts(Pi: Tensor, n_pairs: int, seed: int) -> np.ndarray:
    """`[S, S]` symmetric counts of `n_pairs` unordered pairs of houses drawn from `Pi` (whose diagonal must be 0)."""
    assert float(Pi.diagonal().abs().max()) == 0, "sample_pairs is written for worlds without self-pairs"
    row, col = np.triu_indices(Pi.shape[0], k=1)
    probabilities = Pi.numpy()[row, col]  # (z, z') and (z', z) are the same unordered pair
    W = np.zeros(tuple(Pi.shape))
    W[row, col] = np.random.default_rng(seed).multinomial(n_pairs, probabilities / probabilities.sum())
    return W + W.T


def _table_from_counts(counts: np.ndarray, Pi: Tensor) -> Tensor:
    """Counts as shares of all pairs, rescaled to the marginal of `Pi`."""
    return fit_marginal(t.from_numpy(counts / counts.sum()), Pi.sum(1))


def merge_states(Pi: Tensor, keep: int, drop: int) -> tuple[Tensor, Tensor]:
    """A lossy rendering: the observer cannot tell states `keep` and `drop` apart.

    Returns the positive-pair kernel over the `S - 1` distinguishable states and `index`, a `[S]` tensor giving each
    original state's distinguishable state, so that `embedding[index]` lifts an embedding back to all `S` states.
    """
    n = Pi.shape[0]
    merge = t.arange(n)
    merge[drop] = keep
    _, index = t.unique(merge, return_inverse=True)
    merged = t.zeros(n - 1, n - 1, dtype=Pi.dtype)
    merged.index_put_((index[:, None].expand(n, n), index[None, :].expand(n, n)), Pi, accumulate=True)
    return merged, index


def nuisance_world(Pi_state: Tensor, n_nuisance: int, shared: float) -> tuple[Tensor, Tensor, Tensor]:
    """State plus nuisance: each observation is a (state, nuisance value) pair, nuisance uniform over `n_nuisance` values.

    Draw a state pair from `Pi_state`. Independently of those states, draw nuisance values independently
    (`shared = 0`), copy one to both observations (`shared = 1`), or mix these rules. The positive-pair kernel is
    `Pi_state` times `(1 - shared) * q q^T + shared * diag(q)` with `q` uniform. Returns the kernel over the
    `S * n_nuisance` joint states (state-major order) and the `[S * n_nuisance]` state and nuisance index of each.
    """
    S, m = Pi_state.shape[0], n_nuisance
    q = t.full((m,), 1.0 / m, dtype=Pi_state.dtype)
    nuisance_kernel = (1 - shared) * t.outer(q, q) + shared * t.diag(q)
    Pi = t.kron(Pi_state, nuisance_kernel)
    state = t.arange(S).repeat_interleave(m)
    nuisance = t.arange(m).repeat(S)
    return Pi, state, nuisance


def random_world_pair(generator: t.Generator) -> tuple[Tensor, Tensor, int]:
    """Two random kernels over the same states **with the same marginal**, and an embedding dimension `k`.

    8-39 states, `k` in 1-5, a non-uniform marginal. The second kernel is the first multiplied entrywise by
    `exp(sigma * noise)` (sigma log-uniform in [0.01, 1], so the pair ranges from near-identical to quite different) and
    rescaled to the first kernel's marginal.
    """
    n = int(t.randint(8, 40, (1,), generator=generator))
    k = int(t.randint(1, 6, (1,), generator=generator))
    A = t.rand(n, n, generator=generator, dtype=t.float64) ** 2 + 0.01  # positive, non-uniform
    A = (A + A.T) / 2
    Pi1 = A / A.sum()
    sigma = float(t.exp(t.empty(1).uniform_(-4.6, 0.0, generator=generator)))
    N = t.randn(n, n, generator=generator, dtype=t.float64)
    N = (N + N.T) / 2
    Pi2 = fit_marginal(Pi1 * t.exp(sigma * N), Pi1.sum(1))
    return Pi1, Pi2, k


def edit_world_pair(seed: int, n: int = 30, sigma: float = 0.2) -> tuple[Tensor, Tensor]:
    """Two observers' kernels for the transport experiment: a random world with a non-uniform marginal and a copy whose
    positives are reweighted by `exp(sigma * noise)`, rescaled to the same marginal. `sigma = 0` is the same world."""
    generator = make_generator(seed)
    A = t.rand(n, n, generator=generator, dtype=t.float64) ** 2 + 0.01
    Pi1 = (A + A.T) / 2
    Pi1 = Pi1 / Pi1.sum()
    N = t.randn(n, n, generator=generator, dtype=t.float64)
    N = (N + N.T) / 2
    return Pi1, (fit_marginal(Pi1 * t.exp(sigma * N), Pi1.sum(1)) if sigma > 0 else Pi1.clone())


def random_rotation(k: int, generator: t.Generator) -> Tensor:
    """A random `[k, k]` orthogonal matrix (QR of a Gaussian matrix, signs fixed)."""
    q, r = t.linalg.qr(t.randn(k, k, generator=generator, dtype=t.float64))
    return q * t.sign(t.diag(r))


def lift_merged_kernel(Pi_merged: Tensor, index: Tensor, p: Tensor) -> Tensor:
    """A lossy observer's kernel written on all `S` original states, with the world's own marginal `p`.

    Each merged state's mass is shared among the states it stands for in proportion to `p`, so the lifted kernel is a
    valid positive-pair kernel with marginal `p`: it sits in the same plane as the other observers, and
    `||K1 - K2||_F` and Eq. 3 can be evaluated for it. The lift adds a zero mode, so for positive kept eigenvalues the merged embedding
    repeats on the merged states.
    """
    pm = Pi_merged.sum(1)
    w = p / pm[index]
    return Pi_merged[index][:, index] * w[:, None] * w[None, :]


def whiten(X: Tensor, p: Tensor) -> Tensor:
    """Centre `X` under `p` and make `E_p[X X^T]` the identity (Cholesky), differentiably: the whitened embedding of raw numbers."""
    Xc = X - p @ X
    L = t.linalg.cholesky(Xc.T @ (p[:, None] * Xc))
    return t.linalg.solve_triangular(L, Xc.T, upper=False).T


def train_jepa(Pi: Tensor, k: int, seed: int, loss_fn, max_iter: int = 3000) -> Tensor:
    """An observer found by optimisation, never by an eigendecomposition: minimise `loss_fn(Phi, Phi, Pi)` over whitened `Phi`.

    Start from `randn(S, k)` drawn with `seed`, whiten it (`whiten`) and run L-BFGS on the loss. Only the random start
    differs between observers; `Pi` and the objective are shared. Returns the `[S, k]` float64 embedding.
    """
    p = Pi.double().sum(1)
    X = t.randn(Pi.shape[0], k, generator=make_generator(seed), dtype=t.float64).requires_grad_()
    optimiser = t.optim.LBFGS([X], lr=1, max_iter=max_iter, tolerance_grad=1e-13, tolerance_change=1e-16, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        Phi = whiten(X, p)
        loss = loss_fn(Phi, Phi, Pi)
        loss.backward()
        return loss

    optimiser.step(closure)
    return whiten(X, p).detach()


# ----------------------------------------------------------------------------------------------- figures

RANDOM_NEEDLES = 2 * np.sin(np.pi / 8)  # median error of two needles with independent uniform angles
WORLD_COLOURS = ("C0", "C1", "C3")


def _ring_positions(n_states: int = N_STATES) -> tuple[np.ndarray, np.ndarray]:
    """Houses around a circle, A at the top left, then clockwise B, C and D, with a gap between the groups."""
    group = np.arange(n_states) // (n_states // N_GROUPS)
    place = np.arange(n_states) % (n_states // N_GROUPS)
    angle = np.pi - (group * np.pi / 2 + (place + 0.75) / (n_states // N_GROUPS + 0.5) * np.pi / 2)
    return np.cos(angle), np.sin(angle)


def _label_groups(ax, radius: float = 1.3) -> None:
    for name, angle in zip(GROUPS, (3 * np.pi / 4, np.pi / 4, -np.pi / 4, -3 * np.pi / 4)):
        ax.text(radius * np.cos(angle), radius * np.sin(angle), name, ha="center", va="center", fontsize=11, weight="bold")
    ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), xticks=[], yticks=[], aspect="equal")
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)


def plot_world(Pi: Tensor) -> None:
    """The ring of houses with its links between groups, and the pair table as an image."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw={"width_ratios": [1, 1.15]})
    x, y = _ring_positions()
    corner = {name: (0.62 * np.cos(angle), 0.62 * np.sin(angle)) for name, angle in zip(GROUPS, (3 * np.pi / 4, np.pi / 4, -np.pi / 4, -3 * np.pi / 4))}
    for first, second, place in [("A", "B", 0.5), ("B", "C", 0.5), ("C", "D", 0.5), ("D", "A", 0.5), ("A", "C", 0.3), ("B", "D", 0.3)]:
        weight = float(Pi[6 * GROUPS.index(first), 6 * GROUPS.index(second)] / Pi[0, 1])
        (x0, y0), (x1, y1) = corner[first], corner[second]
        left.plot([x0, x1], [y0, y1], color="0.55", lw=90 * weight, solid_capstyle="round", zorder=1)
        left.text(x0 + place * (x1 - x0), y0 + place * (y1 - y0), f"{weight:.3g}", ha="center", va="center", fontsize=9, zorder=2,
                  bbox={"boxstyle": "round,pad=0.15", "fc": "w", "ec": "none"})
    left.scatter(x, y, s=130, c=[f"C{i // 6}" for i in range(N_STATES)], zorder=3)
    for i in range(N_STATES):
        left.text(x[i], y[i], str(i), ha="center", va="center", fontsize=7, color="w", zorder=4)
    _label_groups(left)
    left.set_title("24 houses. Bars: weight of a pair from two groups", fontsize=10)
    percent = 100 * group_shares(Pi)
    image = right.imshow(percent, cmap="Blues", vmin=0, vmax=6)
    for i in range(4):
        for j in range(4):
            value = float(percent[i, j])
            right.text(j, i, f"{value:.2f}%", ha="center", va="center", color="w" if value > 4 else "k", fontsize=10)
    right.grid(False)
    right.set(xticks=range(4), yticks=range(4), xticklabels=list(GROUPS), yticklabels=list(GROUPS), xlabel="group of the second house",
              ylabel="group of the first house", title="Share of all positive pairs")
    fig.colorbar(image, ax=right, label="% of pairs (colours stop at 6)")
    fig.tight_layout()
    plt.show()


def plot_rings(rows: dict[str, list[tuple[Tensor, float]]]) -> None:
    """One row per world, one ring per observer: every house is coloured by the number the observer gave it."""
    n = max(len(observers) for observers in rows.values())
    fig, axes = plt.subplots(len(rows), n, figsize=(2.3 * n + 1.1, 2.75 * len(rows)), squeeze=False, layout="constrained")
    x, y = _ring_positions()
    for r, (world, observers) in enumerate(rows.items()):
        for c, (Phi, loss) in enumerate(observers):
            values = Phi[:, 0] * (1 if float(Phi[0, 0]) >= 0 else -1)
            dots = axes[r, c].scatter(x, y, c=values.numpy(), cmap="RdBu_r", vmin=-1.5, vmax=1.5, s=75, edgecolor="0.4", linewidth=0.5)
            _label_groups(axes[r, c])
            axes[r, c].set_title(f"{world}, start {c}\nloss {loss:.6f}", fontsize=9)
    fig.colorbar(dots, ax=axes, label="the observer's number (sign: house 0 is positive)", shrink=0.8)
    plt.show()


def plot_agreement(rows: dict[str, list[float]]) -> None:
    """Every pair of trained observers in each world: the error that is left after the best rotation."""
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for i, (world, errors) in enumerate(rows.items()):
        ax.scatter(i + np.linspace(-0.18, 0.18, len(errors)), errors, color=WORLD_COLOURS[i], alpha=0.8, s=30)
    ax.axhline(2**0.5, color="0.35", ls="--", lw=1.2, label=r"worst possible: $\sqrt{2}$")
    ax.set(xticks=range(len(rows)), xticklabels=list(rows), ylim=(-0.05, 1.55), ylabel="RMS error after the best rotation",
           title="Same table, six random starts: every pair of observers")
    ax.legend(fontsize=9, loc="center left")
    fig.tight_layout()
    plt.show()


def _needle_panel(ax, needles: Tensor) -> None:
    circle = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(circle), np.sin(circle), color="0.75", lw=1)
    for x, y in needles.tolist():
        ax.plot([-x, x], [-y, y], color=plt.cm.hsv(np.arctan2(y, x) / np.pi + 0.5), alpha=0.55, lw=1.3)
    ax.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12), xticks=[], yticks=[], aspect="equal")
    ax.grid(False)


def plot_needles(needles: dict[str, dict[int, Tensor]]) -> None:
    """One row per world, one column per number of pairs: every observer is a needle in the plane of the two splits."""
    worlds, sizes = list(needles), list(next(iter(needles.values())))
    fig, axes = plt.subplots(len(worlds), len(sizes), figsize=(2.35 * len(sizes) + 0.5, 2.4 * len(worlds) + 0.4), squeeze=False)
    for r, world in enumerate(worlds):
        for c, size in enumerate(sizes):
            _needle_panel(axes[r, c], needles[world][size])
            if r == 0:
                axes[r, c].set_title(f"{size:,} pairs each", fontsize=10)
            if r == len(worlds) - 1:
                axes[r, c].set_xlabel("split AB | CD", fontsize=9)
        axes[r, 0].set_ylabel(f"{world}\n\nsplit BC | DA", fontsize=9)
    fig.suptitle("50 observers of one town, each with its own sample of pairs", fontsize=11)
    fig.tight_layout()
    plt.show()


def plot_arrow_clouds(arrows: dict[str, dict[int, Tensor]], needles: dict[str, dict[int, Tensor]]) -> None:
    """The count arrow of every observer as a dot, in pairs out of 10,000. The colour is the angle of the needle that was measured for that observer."""
    worlds, sizes = list(arrows), list(next(iter(arrows.values())))
    fig, axes = plt.subplots(len(worlds), len(sizes), figsize=(2.75 * len(sizes) + 0.9, 2.6 * len(worlds) + 0.4), squeeze=False, layout="constrained")
    for r, world in enumerate(worlds):
        for c, size in enumerate(sizes):
            ax, tips = axes[r, c], 10_000 * arrows[world][size].numpy()
            angle = np.degrees(np.arctan2(needles[world][size][:, 1].numpy(), needles[world][size][:, 0].numpy()))
            dots = ax.scatter(tips[:, 0], tips[:, 1], c=angle, cmap="hsv", vmin=-90, vmax=90, s=16, zorder=3)
            ax.plot(0, 0, "k+", ms=13, mew=2, zorder=4)
            low, high = np.minimum(tips.min(0), 0), np.maximum(tips.max(0), 0)
            half = 0.62 * (high - low).max()
            centre = (low + high) / 2
            ax.set(xlim=(centre[0] - half, centre[0] + half), ylim=(centre[1] - half, centre[1] + half), aspect="equal")
            ax.locator_params(nbins=4)
            ax.tick_params(labelsize=7)
            if r == 0:
                ax.set_title(f"{size:,} pairs each", fontsize=10)
            if r == len(worlds) - 1:
                ax.set_xlabel("x: AB + CD minus BC + DA", fontsize=8)
        axes[r, 0].set_ylabel(f"{world}\n\ny: 2 (BD minus AC)", fontsize=8)
    fig.colorbar(dots, ax=axes, label="measured needle angle (degrees)", ticks=[-90, -45, 0, 45, 90], shrink=0.6)
    fig.suptitle("The pair counts of the same observers, per 10,000 pairs (+ marks zero, every panel has its own scale)", fontsize=11)
    plt.show()


def plot_patching(errors: dict[str, list[float]], title: str) -> None:
    """One dot per pair of observers for every patch, with the median."""
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    for i, (name, values) in enumerate(errors.items()):
        ax.scatter(i + np.linspace(-0.2, 0.2, len(values)), values, s=16, alpha=0.6, color=f"C{i}")
        ax.plot([i - 0.28, i + 0.28], [np.median(values)] * 2, color="k", lw=2, label="median" if i == 0 else None)
    ax.axhline(RANDOM_NEEDLES, color="0.35", ls="--", lw=1.2, label="median of two random needles (0.765)")
    ax.set(xticks=range(len(errors)), xticklabels=list(errors), ylim=(-0.05, 1.5), ylabel="error, patched observer 1 vs observer 2", title=title)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    plt.show()


def plot_error_and_bound(sweeps: dict[str, dict[str, list]], aimed: dict[str, tuple[float, float]], cap: float = 2**0.5) -> None:
    """Left: median error with its 10-90% band and the median bound against the number of pairs. Right: error against bound for every pair of observers."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.9))
    for i, (world, d) in enumerate(sweeps.items()):
        errors, bounds = np.array(d["errors"]), np.array(d["bounds"])
        low, middle, high = np.quantile(errors, [0.1, 0.5, 0.9], axis=1)
        left.fill_between(d["pairs"], low, high, color=WORLD_COLOURS[i], alpha=0.18, lw=0)
        left.plot(d["pairs"], middle, "o-", color=WORLD_COLOURS[i], label=f"{world}: error")
        left.plot(d["pairs"], np.median(bounds, axis=1), ":", color=WORLD_COLOURS[i], lw=2, label=f"{world}: Eq. 3")
        right.scatter(bounds.ravel(), errors.ravel(), s=7, alpha=0.35, color=WORLD_COLOURS[i], label=f"{world}: two samples", rasterized=True)
    left.axhline(cap, color="0.35", ls="--", lw=1.2, label=r"ceiling $\sqrt{2}$")
    left.set(xscale="log", yscale="log", xlabel="pairs seen by each observer", ylabel="RMS error (band: 10 to 90%)",
             title="Two observers of one town, k = 1")
    left.legend(fontsize=8, ncol=2, loc="lower left")
    line = np.array([1e-4, 1e3])
    right.plot(line, line, color="0.35", lw=1.2, label="error = bound")
    right.axhline(cap, color="0.35", ls="--", lw=1.2, label=r"ceiling $\sqrt{2}$")
    for (name, (error, bound)), marker in zip(aimed.items(), ("*", "D"), strict=False):
        right.scatter([bound], [error], marker=marker, s=260 if marker == "*" else 45, color="k" if marker == "*" else "w", edgecolor="k", zorder=5, label=name)
    right.set(xscale="log", yscale="log", xlabel="Eq. 3 bound", ylabel="RMS error", xlim=(8e-3, 5e2), ylim=(1e-4, 4), title="How much of the bound is used?")
    right.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    plt.show()


def plot_modality_gap(pair_counts, gaps: dict[float, list[list[float]]], floors: dict[float, float]) -> None:
    """The error between two modalities against the number of pairs: median and 10-90% band, with the error for exact tables as a dashed line."""
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    colours = plt.cm.viridis(np.linspace(0.0, 0.85, len(gaps)))
    for (shared, errors), colour in zip(gaps.items(), colours):
        low, middle, high = np.quantile(np.array(errors), [0.1, 0.5, 0.9], axis=1)
        ax.fill_between(pair_counts, low, high, color=colour, alpha=0.2, lw=0)
        ax.plot(pair_counts, middle, "o-", color=colour, label=f"{shared:.0%} of colours copied")
        if floors[shared] > 1e-6:
            ax.axhline(floors[shared], color=colour, ls="--", lw=1.2)
            ax.text(pair_counts[0] * 0.8, floors[shared] + 0.03, f"squared error {floors[shared] ** 2:.0f}", fontsize=8, color=colour, va="bottom")
    ax.set(xscale="log", ylim=(-0.05, 2.75), xlabel="pairs seen by each observer", ylabel="RMS error after the best rotation",
           title="A photo observer against a description observer (dashed: exact tables)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    plt.show()


def plot_anchor_accuracy(mapped: dict[float, tuple[list[float], list[float]]]) -> None:
    """One dot per world: how many states find their partner through 8 anchors, against the misalignment of the two observers."""
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for i, (sigma, (errors, accuracies)) in enumerate(mapped.items()):
        ax.scatter(errors, accuracies, s=26, alpha=0.75, color=f"C{i}", label=rf"$\sigma$ = {sigma}")
    ax.axhline(1 / 30, color="0.35", ls="--", lw=1.2, label="guessing (1 in 30)")
    ax.set(xlabel="misalignment of the two observers", ylabel="share of states that find their partner", ylim=(-0.03, 1.05), title="Mapping 22 states with 8 anchors, 30 worlds per noise level")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def plot_quiz_runs(panels: list[tuple[str, dict[str, list[float]]]]) -> None:
    """One panel per question: every pair of observers as a dot, medians as bars, single results as diamonds."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 4.1), sharey=True)
    for ax, (title, runs) in zip(axes, panels):
        for i, (_, values) in enumerate(runs.items()):
            if len(values) == 1:
                ax.scatter([i], values, marker="D", s=50, color=f"C{i}")
            else:
                ax.scatter(i + np.linspace(-0.22, 0.22, len(values)), values, s=9, alpha=0.5, color=f"C{i}")
                ax.plot([i - 0.3, i + 0.3], [np.median(values)] * 2, color="k", lw=2)
        ax.set(xticks=range(len(runs)), xticklabels=list(runs), xlim=(-0.6, len(runs) - 0.4), ylim=(-0.05, 2.05))
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("RMS error after the best rotation")
    fig.tight_layout()
    plt.show()
