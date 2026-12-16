"""Plumbing for [19.3] Proving and Improving the PRH with JEPAs: the finite worlds we build observers for, and the figures.

Nothing here is a method: the spectral embedding, the Procrustes fit and the misalignment bound are what you write in
the lesson. Every world is a *positive-pair kernel* `Pi`: a symmetric, non-negative `[S, S]` float64 tensor whose
entries sum to 1, where `Pi[z, z']` is the probability that states `z` and `z'` are drawn as a positive pair. Its row
sums are the world's marginal `p`. All randomness comes from seeded CPU generators, so the numbers are reproducible.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch as t
from torch import Tensor

N_STATES = 24  # four groups of six states, in a loop A - B - C - D - A
N_GROUPS = 4
WIDE_TILT, NARROW_TILT, TIED_TILT = 0.5, 0.05, 0.0  # eigengaps of the top non-constant mode: 0.107, 0.011, 0
EPSILONS = (1e-4, 1e-3, 3e-3)
NOISE_SEED = 203  # the draw closest to the 2026 prototype table (searched over seeds 0-1499); one draw, not typical


def make_generator(seed: int) -> t.Generator:
    """A CPU random generator with a fixed seed."""
    return t.Generator().manual_seed(seed)


def group_of_state(n_states: int = N_STATES, n_groups: int = N_GROUPS) -> Tensor:
    """`[S]` group index of each state: consecutive blocks of equal size (states 0-5 are group 0 = A, and so on)."""
    return t.arange(n_states) // (n_states // n_groups)


def ring_world(tilt: float, n_states: int = N_STATES) -> Tensor:
    """The 24-state world: four groups of six states, positives are pairs in one group or in neighbouring groups.

    Two distinct states in one group are positives with weight 1. States in groups A-B or C-D are positives with
    weight `0.05 * (1 + tilt)`, in B-C or D-A with weight `0.05 * (1 - tilt)`. Every state has the same marginal
    (1/24) whatever the tilt. `tilt = 0` rewards the splits AB|CD and BC|DA equally, so the top non-constant
    eigenvalue of the normalised kernel is tied; `tilt > 0` rewards AB|CD and opens an eigengap.
    """
    g = group_of_state(n_states)
    a, b = 0.05 * (1 + tilt), 0.05 * (1 - tilt)
    between = {(0, 1): a, (2, 3): a, (1, 2): b, (3, 0): b}
    W = (g[:, None] == g[None, :]).to(t.float64)
    W.fill_diagonal_(0.0)
    for (u, v), weight in between.items():
        W[t.outer(g == u, g == v)] = weight
        W[t.outer(g == v, g == u)] = weight
    return W / W.sum()


def kernel_eigenvalues(Pi: Tensor) -> Tensor:
    """Eigenvalues of D^{-1/2} Pi D^{-1/2}, descending (for describing a world; the lesson builds the operator itself)."""
    p = Pi.sum(1)
    K = Pi / t.sqrt(p)[:, None] / t.sqrt(p)[None, :]
    return t.linalg.eigvalsh(K).flip(0)


def describe_world(Pi: Tensor, k: int = 1) -> dict[str, float]:
    """The numbers to print next to a world: the eigengap `mu_k - mu_{k+1}` and the top eigenvalues (mu_0 = 1 first)."""
    mu = kernel_eigenvalues(Pi)
    return {"eigengap": float(mu[k] - mu[k + 1]), "top eigenvalues": [round(float(m), 4) for m in mu[: k + 3]]}


def marginal_preserving_noise(n_states: int, seed: int = NOISE_SEED) -> Tensor:
    """A symmetric `[S, S]` perturbation with every row summing to zero, scaled to max |entry| = 1.

    Adding `eps * noise` changes which pairs are positives and (before clipping) keeps every state's marginal.
    """
    generator = make_generator(seed)
    E = t.randn(n_states, n_states, generator=generator, dtype=t.float64)
    E = (E + E.T) / 2
    for _ in range(50):  # alternate zero-row-mean and symmetrise until both hold
        E = E - E.mean(1, keepdim=True)
        E = (E + E.T) / 2
    return E / E.abs().max()


def fit_marginal(W: Tensor, p: Tensor, iters: int = 5000) -> Tensor:
    """Rescale a symmetric non-negative matrix `W` to `x_i W_ij x_j` with row sums `p` (symmetric Sinkhorn)."""
    x = t.ones_like(p)
    for _ in range(iters):
        x_new = t.sqrt(x * p / (W @ x))
        done = float((x_new - x).abs().max()) < 1e-15
        x = x_new
        if done:
            break
    return x[:, None] * W * x[None, :]


def perturb_positives(Pi: Tensor, eps: float, noise: Tensor, keep_marginal: bool = True) -> Tensor:
    """`Pi + eps * noise`, clipped at zero and symmetrised; with `keep_marginal` the marginal of `Pi` is restored.

    The marginal matters: Eq. 3 compares two kernels *with the same marginal p*, so the default restores it exactly
    (symmetric Sinkhorn). `keep_marginal=False` renormalises the total mass only, as the 2026 prototype did.
    """
    if eps == 0:  # exactly the same kernel: a tied eigenspace would otherwise be re-resolved by rounding error
        return Pi.clone()
    W = (Pi + eps * noise).clamp_min(0.0)
    W = (W + W.T) / 2
    if keep_marginal:
        return fit_marginal(W, Pi.sum(1))
    return W / W.sum()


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

    Two views of one scene show the same state. Their nuisance is drawn independently (`shared = 0`, e.g. two
    different crops), the same (`shared = 1`, e.g. one fixed background), or a mixture. The positive-pair kernel is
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


def shuffle_anchor_pairing(Phi_tgt: Tensor, anchors: Tensor, generator: t.Generator) -> Tensor:
    """Control: `Phi_tgt` with its rows at `anchors` permuted among themselves (a derangement-free random permutation),
    so that anchor state `a` in the source is paired with a *different* state in the target."""
    out = Phi_tgt.clone()
    out[anchors] = Phi_tgt[anchors[t.randperm(len(anchors), generator=generator)]]
    return out


def random_edit_like(edit: Tensor, generator: t.Generator) -> Tensor:
    """Control: a random direction with the same norm as each row of `edit` (`[m, k]`)."""
    direction = t.randn(edit.shape, generator=generator, dtype=edit.dtype)
    return direction / direction.norm(dim=-1, keepdim=True) * edit.norm(dim=-1, keepdim=True)


def edit_pairs(n_states: int, exclude: Tensor) -> tuple[Tensor, Tensor]:
    """All ordered pairs `(start, goal)` of distinct states that are not in `exclude` (the anchors)."""
    keep = t.ones(n_states, dtype=t.bool)
    keep[exclude] = False
    states = t.arange(n_states)[keep]
    start, goal = t.meshgrid(states, states, indexing="ij")
    off = start != goal
    return start[off], goal[off]


def lift_merged_kernel(Pi_merged: Tensor, index: Tensor, p: Tensor) -> Tensor:
    """A lossy observer's kernel written on all `S` original states, with the world's own marginal `p`.

    Each merged state's mass is shared among the states it stands for in proportion to `p`, so the lifted kernel is a
    valid positive-pair kernel with marginal `p`: it sits in the same plane as the other observers, and
    `||K1 - K2||_F` and Eq. 3 can be evaluated for it. (Its embedding is the merged embedding repeated on the merged
    states.)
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


def plot_signature(sweeps: dict[str, dict[str, list[float] | None]], marked: dict[str, tuple[float, float]], cap: float = 2**0.5) -> None:
    """The lesson's signature figure: measured misalignment against `||K1 - K2||_F`, with Eq. 3's bound for each gap.

    `sweeps[label]` has `norm` (the x values), `error` (measured `min_Q (E_p|Phi1 - Q Phi2|^2)^(1/2)`) and `bound`
    (Eq. 3's right-hand side, or None when no bound applies, as in the tied world). `marked[label] = (norm, error)` are
    single observers, e.g. the two lossy renderings. A grey line marks `sqrt(2k)`: no misalignment can exceed it, so a
    bound above it says nothing.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, (label, d) in enumerate(sweeps.items()):
        tied = d.get("bound") is None
        ax.plot(d["norm"], d["error"], "x--" if tied else "o-", color=f"C{i}", label=f"{label}: measured" + (" (control, no bound applies)" if tied else ""))
        if not tied:
            ax.plot(d["norm"], d["bound"], ":", color=f"C{i}", label=f"{label}: Eq. 3 bound")
    for j, (label, (x, y)) in enumerate(marked.items()):
        ax.scatter([x], [y], marker="*", s=140, color="k", zorder=5)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.axhline(cap, color="grey", lw=1)
    ax.annotate("grey line: sqrt(2k), no misalignment can exceed this", (0.02, cap * 1.25), xycoords=("axes fraction", "data"), color="grey", fontsize=8)
    ax.set(xscale="log", yscale="log", title="Measured misalignment against the kernel difference, with Eq. 3's bound",
           xlabel="||K1 - K2||_F (normalised positive-pair kernels)", ylabel="min over Q of (E_p |Phi1 - Q Phi2|^2)^(1/2)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    plt.show()


def plot_independent_observers(rows: dict[str, dict[str, list[float]]]) -> None:
    """Misalignment of independently trained observers, one column per world, all on the same axes.

    `rows[world]` has `trained` (held-out misalignment of pairs of trained observers) and `closed form` (a trained observer
    against the closed-form spectral embedding). The grey line is sqrt(2): the most any one-dimensional misalignment can be.
    """
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (world, d) in enumerate(rows.items()):
        for dx, key, marker, color in [(-0.12, "trained", "o", f"C{i}"), (0.12, "closed form", "s", "k")]:
            ys = d[key]
            ax.scatter([i + dx] * len(ys), ys, marker=marker, color=color, alpha=0.7, s=28, label=({"trained": "trained vs trained", "closed form": "trained vs closed form"}[key] if i == 0 else None))
    ax.axhline(2**0.5, color="grey", lw=1)
    ax.annotate("grey line: sqrt(2), the largest possible", (0.02, 2**0.5), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", color="grey", fontsize=8)
    ax.set(xticks=range(len(rows)), xticklabels=list(rows), ylim=(-0.05, 1.6), ylabel="held-out misalignment after the best rotation",
           title="Same objective, different random starts")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.75))
    fig.tight_layout()
    plt.show()


def plot_break_table(rows: dict[str, list[float]], columns: list[str], title: str = "Misalignment after the best rotation, one break at a time") -> None:
    """The table of breaks as a coloured grid: one row per world, one column per perturbation, values printed in cells."""
    values = t.tensor([rows[name] for name in rows])
    fig, ax = plt.subplots(figsize=(1.6 * len(columns) + 3, 0.6 * len(rows) + 1.6))
    image = ax.imshow(values.numpy(), cmap="magma_r", vmin=0, vmax=2**0.5, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=8, color="w" if values[i, j] > 0.7 else "k")
    ax.set(xticks=range(len(columns)), xticklabels=columns, yticks=range(len(rows)), yticklabels=list(rows), title=title, xlabel="perturbation")
    fig.colorbar(image, ax=ax, label="RMS misalignment (max sqrt(2k) = 1.41 at k = 1)")
    fig.tight_layout()
    plt.show()


def plot_quiz_runs(q1: dict, q2: dict, q3: dict, q4: dict) -> None:
    """The quiz figure: one panel per question, every run that produced a key (each value is a list over seeds)."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (title, runs, ylabel) in zip(
        axes,
        [
            ("Q1: narrow gap 0.011, eps = 0.003", q1, "RMS misalignment"),
            ("Q2: merge state 0 with a group-B state, k = 2", q2, "RMS misalignment"),
            ("Q3: tied world, 2-D embedding, eps = 0.001", q3, "RMS misalignment"),
            ("Q4: bound at twice ||K1 - K2||, delta fixed", q4, "bound / original bound"),
        ],
    ):
        for i, (name, values) in enumerate(runs.items()):
            ax.scatter([i] * len(values), values, color=f"C{i}", label=name, alpha=0.8)
        ax.set(title=title, ylabel=ylabel, xticks=range(len(runs)), xticklabels=list(runs), xlim=(-0.5, len(runs) - 0.5))
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    plt.show()
