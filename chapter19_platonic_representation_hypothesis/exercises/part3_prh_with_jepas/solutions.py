# %%


MAIN = __name__ == "__main__"

# %%

import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as t
from IPython import get_ipython
from torch import Tensor

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter19_platonic_representation_hypothesis.exercises.part3_prh_with_jepas import tests, utils
from chapter19_platonic_representation_hypothesis.exercises.part3_prh_with_jepas.utils import (
    EPSILONS, N_GROUPS, N_STATES, NARROW_TILT, TIED_TILT, WIDE_TILT, make_generator,
)

if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    run_started = time.perf_counter()

# %%

def validate_positive_kernel(Pi: Tensor, atol: float = 1e-8) -> Tensor:
    """Check that `Pi` is a joint distribution over positive pairs and return its marginal `p = Pi.sum(1)`.

    Symmetric (so row sums equal column sums), non-negative, total mass 1, and every state has positive marginal.
    Raises ValueError otherwise.
    """
    if Pi.ndim != 2 or Pi.shape[0] != Pi.shape[1]:
        raise ValueError(f"Pi must be a square matrix, got shape {tuple(Pi.shape)}")
    Pi = Pi.double()
    if not t.isfinite(Pi).all():
        raise ValueError("Pi has non-finite entries")
    if (Pi < 0).any():
        raise ValueError("Pi has negative entries")
    if not t.allclose(Pi, Pi.T, atol=atol, rtol=0):
        raise ValueError("Pi is not symmetric: a positive pair (z, z') must be as likely as (z', z)")
    if abs(float(Pi.sum()) - 1.0) > atol:
        raise ValueError(f"Pi's entries must sum to 1, got {float(Pi.sum()):.6f}")
    p = Pi.sum(1)
    if (p <= 0).any():
        raise ValueError("some state has zero marginal probability")
    return p


if MAIN:
    tests.test_validate_positive_kernel(validate_positive_kernel)

# %%

def normalized_pair_operator(Pi: Tensor) -> Tensor:
    """`K = D^{-1/2} Pi D^{-1/2}` with `D = diag(p)`: the normalised adjacency of the graph the positives draw."""
    p = validate_positive_kernel(Pi)
    s = p.rsqrt()
    return Pi.double() * s[:, None] * s[None, :]


if MAIN:
    tests.test_normalized_pair_operator(normalized_pair_operator)

# %%

def spectral_embedding(Pi: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """The spectral JEPA solution `Phi = (v_1, ..., v_k) / sqrt(p)` and all eigenvalues of K, descending (`mu_0 = 1` first).

    The constant mode `v_0 = sqrt(p)` is dropped. Each column's sign is fixed (largest entry positive).
    """
    K = normalized_pair_operator(Pi)
    n = K.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"need 1 <= k < {n}, got k = {k}")
    mu, V = t.linalg.eigh(K)
    mu, V = mu.flip(0), V.flip(1)  # descending
    if float(mu[1]) >= 1 - 1e-9:
        raise ValueError("cannot isolate the constant mode: check for disconnected components")
    p = Pi.double().sum(1)
    Phi = V[:, 1 : k + 1] / p.sqrt()[:, None]
    signs = t.sign(Phi.gather(0, Phi.abs().argmax(0, keepdim=True)))
    return Phi * signs, mu


if MAIN:
    tests.test_spectral_embedding(spectral_embedding)

# %%

def weighted_procrustes(Phi1: Tensor, Phi2: Tensor, p: Tensor) -> Tensor:
    """`Q` in O(k) minimising `sum_z p(z) |Phi1(z) - Q Phi2(z)|^2` (rows are states, so `Phi1 ~ Phi2 @ Q.T`)."""
    w = p.double().sqrt()[:, None]
    U, _, Vh = t.linalg.svd((w * Phi2.double()).T @ (w * Phi1.double()))
    return (U @ Vh).T


def population_prediction_loss(Phi1: Tensor, Phi2: Tensor, Pi: Tensor) -> Tensor:
    """The JEPA population loss with an identity predictor: `sum_{z,z'} Pi[z,z'] |Phi1(z) - Phi2(z')|^2`."""
    d2 = t.cdist(Phi1.double(), Phi2.double()).square()
    return (Pi.double() * d2).sum()


if MAIN:
    tests.test_weighted_procrustes(weighted_procrustes)
    tests.test_population_prediction_loss(population_prediction_loss)

# %%

if MAIN:
    Pi = utils.ring_world(WIDE_TILT)
    p = validate_positive_kernel(Pi)
    Phi1, mu = spectral_embedding(Pi, 2)
    info = utils.describe_world(Pi, 1)
    print(f"world: {N_STATES} states in {N_GROUPS} groups, marginal p = {float(p[0]):.4f} for every state")
    print(f"top eigenvalues of K: {info['top eigenvalues']}; eigengap mu_1 - mu_2 = {info['eigengap']:.3f}")
    print(f"loss at the spectral embedding: {float(population_prediction_loss(Phi1, Phi1, Pi)):.4f}; 2 * sum(1 - mu_i), i = 1..2: {float(2 * (1 - mu[1:3]).sum()):.4f}")
    print(f"loss of the collapsed embedding (every state at one point): {float(population_prediction_loss(t.zeros(N_STATES, 2), t.zeros(N_STATES, 2), Pi)):.4f}")

# %%

def heldout_misalignment(Phi1: Tensor, Phi2: Tensor, p: Tensor, fit: Tensor) -> float:
    """Fit the rotation on the states where `fit` is True; return the p-weighted RMS misalignment on the other states."""
    held = ~fit
    if not fit.any() or not held.any():
        raise ValueError("need some states to fit the rotation on and some to score it on")
    Q = weighted_procrustes(Phi1[fit], Phi2[fit], p[fit])
    return float(((p[held] * (Phi1[held] - Phi2[held] @ Q.T).square().sum(1)).sum() / p[held].sum()).sqrt())


if MAIN:
    tests.test_heldout_misalignment(heldout_misalignment)

# %%

if MAIN:
    worlds = [("wide", WIDE_TILT), ("narrow", NARROW_TILT), ("tied", TIED_TILT)]
    fit = t.arange(N_STATES) % 2 == 0  # fit the rotation on the even states, score on the odd ones
    agreement = {}
    print(f"{'world':<7} {'gap':>6}   {'trained loss':>12} {'2*(1 - mu_1)':>13}   {'worst pair':>10} {'worst vs closed form':>21}")
    for name, tilt in worlds:
        Pi_w = utils.ring_world(tilt)
        p_w = validate_positive_kernel(Pi_w)
        observers = [utils.train_jepa(Pi_w, 1, seed, population_prediction_loss) for seed in range(6)]
        closed, mu_w = spectral_embedding(Pi_w, 1)
        pairs = [heldout_misalignment(observers[i], observers[j], p_w, fit) for i in range(6) for j in range(i + 1, 6)]
        versus_closed = [heldout_misalignment(closed, observer, p_w, fit) for observer in observers]
        agreement[f"{name} (gap {utils.describe_world(Pi_w, 1)['eigengap']:.3f})"] = {"trained": pairs, "closed form": versus_closed}
        losses = [float(population_prediction_loss(obs, obs, Pi_w)) for obs in observers]
        optimum = float(2 * (1 - mu_w[1]))
        assert max(abs(value - optimum) for value in losses) < 1e-6, "Check the loss and its gradient before comparing optima."
        loss = losses[0]
        print(f"{name:<7} {utils.describe_world(Pi_w, 1)['eigengap']:>6.3f}   {loss:>12.4f} {float(2 * (1 - mu_w[1])):>13.4f}   {max(pairs):>10.4f} {max(versus_closed):>21.4f}")
    utils.plot_independent_observers(agreement)

# %%

def misalignment_and_bound(Pi1: Tensor, Pi2: Tensor, k: int) -> tuple[float, float]:
    """Measured misalignment and Eq. 3's bound for two observers of one world.

    Returns `(min_Q (E_p |Phi1 - Q Phi2|^2)^{1/2}, 2 sqrt(2) / delta * min(sqrt(k) |K1 - K2|_2, |K1 - K2|_F))`, with
    `delta = mu_k - mu_{k+1}` of `K2`. Return `inf` for `delta <= 1e-12`. Raises ValueError if the kernels differ in marginal.
    """
    p1, p2 = validate_positive_kernel(Pi1), validate_positive_kernel(Pi2)
    if p1.shape != p2.shape:
        raise ValueError("Eq. 3 compares the same states")
    if not t.allclose(p1, p2, atol=0, rtol=1e-12):
        raise ValueError("Eq. 3 needs Pi1 and Pi2 to have the same marginal p")
    n = Pi1.shape[0]
    if not 1 <= k <= n - 2:
        raise ValueError(f"need 1 <= k <= {n - 2} so that mu_(k+1) exists, got k = {k}")
    Phi1, _ = spectral_embedding(Pi1, k)
    Phi2, mu2 = spectral_embedding(Pi2, k)
    Q = weighted_procrustes(Phi1, Phi2, p1)
    misalignment = (p1 * (Phi1 - Phi2 @ Q.T).square().sum(1)).sum().sqrt()
    delta = float(mu2[k] - mu2[k + 1])
    diff = normalized_pair_operator(Pi1) - normalized_pair_operator(Pi2)
    norm = min(math.sqrt(k) * float(t.linalg.matrix_norm(diff, 2)), float(t.linalg.matrix_norm(diff, "fro")))
    bound = 2 * math.sqrt(2) / delta * norm if delta > 1e-12 else float("inf")
    return float(misalignment), bound


if MAIN:
    tests.test_misalignment_and_bound(misalignment_and_bound)
    tests.test_bound_on_random_worlds(misalignment_and_bound)

# %%

if MAIN:
    noise = utils.marginal_preserving_noise(N_STATES)  # one fixed draw: the same nudge pattern for every world
    worlds = [("wide", WIDE_TILT), ("narrow", NARROW_TILT), ("tied", TIED_TILT)]
    break_rows = {}
    print(f"{'world':<7} {'gap':>6}   " + "   ".join(f"eps = {eps:<6}" for eps in EPSILONS) + "      (misalignment, Eq. 3 bound)")
    for name, tilt in worlds:
        Pi1 = utils.ring_world(tilt)
        gap = utils.describe_world(Pi1, 1)["eigengap"]
        results = [misalignment_and_bound(Pi1, utils.perturb_positives(Pi1, eps, noise), 1) for eps in EPSILONS]
        break_rows[f"{name} (gap {gap:.3f})"] = [err for err, _ in results]
        print(f"{name:<7} {gap:>6.3f}   " + "   ".join(f"{err:5.3f} ({bound:6.2f})" for err, bound in results))
    utils.plot_break_table(break_rows, [f"eps = {eps}" for eps in EPSILONS])

# %%

if MAIN:
    def kernel_distance(Pi1: Tensor, Pi2: Tensor) -> float:
        """||K1 - K2||_F of the two observers' normalised pair operators."""
        return float(t.linalg.matrix_norm(normalized_pair_operator(Pi1) - normalized_pair_operator(Pi2), "fro"))
    Pi = utils.ring_world(WIDE_TILT)
    p = Pi.sum(1)
    lifted_merges = {}
    for name, other in [("merge states 0 and 1 (same group A)", 1), ("merge states 0 and 12 (across the kept split)", 12)]:
        merged, index = utils.merge_states(Pi, 0, other)
        lifted = utils.lift_merged_kernel(merged, index, p)
        err, bound = misalignment_and_bound(Pi, lifted, 1)
        lifted_merges[other] = lifted
        print(f"{name}: misalignment {err:.3f}, ||K1 - K2||_F = {kernel_distance(Pi, lifted):.6f}, Eq. 3 bound {bound:.2f}")
    within, across = lifted_merges[1], lifted_merges[12]
    alpha = kernel_distance(Pi, within) / kernel_distance(Pi, across)
    matched = (1 - alpha) * Pi + alpha * across
    matched_error, matched_bound = misalignment_and_bound(Pi, matched, 1)
    matched_distance = kernel_distance(Pi, matched)
    assert math.isclose(matched_distance, kernel_distance(Pi, within), rel_tol=1e-10)
    print(f"mix {alpha:.3f} across: misalignment {matched_error:.3f}, ||K1 - K2||_F = {matched_distance:.6f}, Eq. 3 bound {matched_bound:.2f}")
    for k in (1, 2):
        Phi, mu = spectral_embedding(Pi, k)
        print(f"k = {k}: loss at the spectral embedding {float(population_prediction_loss(Phi, Phi, Pi)):.4f}, "
              f"at the collapsed embedding {float(population_prediction_loss(t.zeros(N_STATES, k), t.zeros(N_STATES, k), Pi)):.4f}")

# %%

if MAIN:
    eps_grid = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
    sweeps = {}
    for label, tilt in [("gap 0.107", WIDE_TILT), ("gap 0.011", NARROW_TILT), ("tied (gap 0)", TIED_TILT)]:
        Pi1 = utils.ring_world(tilt)
        sweep = {"norm": [], "error": [], "bound": []}
        for eps in eps_grid:
            Pi2 = utils.perturb_positives(Pi1, eps, noise)
            err, bound = misalignment_and_bound(Pi1, Pi2, 1)
            sweep["norm"].append(kernel_distance(Pi1, Pi2))
            sweep["error"].append(err)
            sweep["bound"].append(bound)
            print(f"{label:<13} eps = {eps:<7} ||K1 - K2||_F = {sweep['norm'][-1]:.5f}   misalignment {err:.4f}   Eq. 3 bound {bound:8.3f}")
        sweeps[label] = sweep
    
    Pi = utils.ring_world(WIDE_TILT)
    marked = {}
    for label, other in [("merge in A (zero)", 1), ("merge across split", 12)]:
        merged, index = utils.merge_states(Pi, 0, other)
        lifted = utils.lift_merged_kernel(merged, index, Pi.sum(1))
        err, _ = misalignment_and_bound(Pi, lifted, 1)
        marked[label] = (kernel_distance(Pi, lifted), max(err, 1e-6))  # a misalignment of 0 can't sit on a log axis: drawn at 1e-6
    marked["partial cross-split mixture"] = (matched_distance, matched_error)
    utils.plot_signature(sweeps, marked)

# %%

def nuisance_share(Phi: Tensor, nuisance_labels: Tensor, state_labels: Tensor, p: Tensor) -> tuple[float, float]:
    """R^2 of the embedding on the nuisance and on the state: the share of its p-weighted variance explained by each label.

    Both use weighted, centred variation, summed over all coordinates. Reject constant embeddings.
    """
    if (Phi == Phi[0]).all():
        raise ValueError("A constant embedding has no variance to explain.")
    Phi, p = Phi.double(), p.double() / p.sum()
    Phi = Phi - (p[:, None] * Phi).sum(0)
    total = (p[:, None] * Phi.square()).sum()

    def share(labels: Tensor) -> float:
        between = Phi.new_zeros(())
        for c in labels.unique():
            m = labels == c
            mean = (p[m, None] * Phi[m]).sum(0) / p[m].sum()
            between = between + p[m].sum() * mean.square().sum()
        return float(between / total)

    return share(nuisance_labels), share(state_labels)


if MAIN:
    tests.test_nuisance_share(nuisance_share)

# %%

if MAIN:
    Pi_state = utils.ring_world(WIDE_TILT)
    for shared in (0.0, 0.8, 0.99):
        Pi, state, nuisance = utils.nuisance_world(Pi_state, 4, shared)
        Phi, mu = spectral_embedding(Pi, 3)
        nuisance_r2, state_r2 = nuisance_share(Phi, nuisance, state, Pi.sum(1))
        print(f"shared = {shared:<4}: eigenvalues mu_1..mu_4 = {[round(float(m), 3) for m in mu[1:5]]}; "
              f"share on nuisance {nuisance_r2:.3f}, on state {state_r2:.3f}")

# %%

def transport_edit(Phi_src: Tensor, Phi_tgt: Tensor, anchors: Tensor, edit_src: Tensor, p: Tensor) -> Tensor:
    """Carry an edit of the source embedding into the target's coordinates, through a rotation fitted on the anchors only."""
    k = Phi_src.shape[1]
    if len(anchors) < k:
        raise ValueError(f"need at least k = {k} anchor states to fix a rotation, got {len(anchors)}")
    Q = weighted_procrustes(Phi_tgt[anchors], Phi_src[anchors], p[anchors])
    return edit_src.double() @ Q.T


def edit_landing_accuracy(Phi_tgt: Tensor, start: Tensor, goal: Tensor, edit_tgt: Tensor) -> float:
    """The exact state oracle: the fraction of edits whose start embedding plus edit has the goal as its nearest state."""
    landed = Phi_tgt[start].double() + edit_tgt.double()
    nearest = t.cdist(landed, Phi_tgt.double()).argmin(1)
    return float((nearest == goal).double().mean())


if MAIN:
    tests.test_transport_edit(transport_edit)
    tests.test_edit_landing_accuracy(edit_landing_accuracy)

# %%

def compare_transport(
    Phi_src: Tensor, Phi_tgt: Tensor, p: Tensor, anchors: Tensor, shuffled_anchors: Tensor, directions: Tensor
) -> dict[str, float]:
    """Score the same ordered non-anchor edits with a real fit, shuffled fit, length control and no map."""
    start, goal = utils.edit_pairs(len(p), anchors)
    edit = Phi_src[goal] - Phi_src[start]
    shuffled = Phi_tgt.clone()
    shuffled[anchors] = Phi_tgt[shuffled_anchors]
    random_edit = directions / directions.norm(dim=-1, keepdim=True) * edit.norm(dim=-1, keepdim=True)
    candidates = {
        "real map": transport_edit(Phi_src, Phi_tgt, anchors, edit, p),
        "shuffled anchors": transport_edit(Phi_src, shuffled, anchors, edit, p),
        "random edit": transport_edit(Phi_src, Phi_tgt, anchors, random_edit, p),
        "untransported": edit,
    }
    return {name: edit_landing_accuracy(Phi_tgt, start, goal, candidate) for name, candidate in candidates.items()}


if MAIN:
    tests.test_compare_transport(compare_transport)

# %%

if MAIN:
    def transport_inputs(seed: int, sigma: float, k: int = 3, n_anchors: int = 8):
        """Keep the anchor set and random coordinates paired across changes to sigma."""
        Pi1, Pi2 = utils.edit_world_pair(seed, 30, sigma)
        Phi_src, _ = spectral_embedding(Pi1, k)
        Phi_tgt, _ = spectral_embedding(Pi2, k)
        generator = make_generator(seed + 1)
        Phi_tgt = Phi_tgt @ utils.random_rotation(k, generator)
        anchors = t.randperm(30, generator=generator)[:n_anchors]
        return Phi_src, Phi_tgt, Pi1.sum(1), anchors, generator
    # Trace one edit from seed 0. Neither state 1 nor state 2 is an anchor.
    for sigma in (0.0, 0.2):
        src, tgt, p, anchors, _ = transport_inputs(0, sigma)
        landed = tgt[1] + transport_edit(src, tgt, anchors, src[2] - src[1], p)
        nearest = (tgt - landed).norm(dim=1).argmin()
        print(f"sigma = {sigma}, edit 1 -> 2, nearest target state = {nearest.item()}")

# %%

if MAIN:
    def transport_trial(seed: int, sigma: float, k: int = 3, n_anchors: int = 8) -> dict[str, float]:
        """One world pair with the same held-out edits in every condition."""
        src, tgt, p, anchors, generator = transport_inputs(seed, sigma, k, n_anchors)
        shuffled_anchors = anchors[t.randperm(len(anchors), generator=generator)]
        n_held = len(p) - len(anchors)
        directions = t.randn(n_held * (n_held - 1), k, generator=generator, dtype=src.dtype)
        return compare_transport(src, tgt, p, anchors, shuffled_anchors, directions)
    # First average within each world, then give each world the same weight.
    names = ("real map", "shuffled anchors", "random edit", "untransported")
    print(f"{'sigma':>6}  " + "  ".join(f"{name:>16}" for name in names))
    for sigma in (0.0, 0.1, 0.2, 0.4):
        trials = [transport_trial(seed, sigma) for seed in range(10)]
        print(f"{sigma:>6}  " + "  ".join(f"{np.mean([trial[name] for trial in trials]):>16.2f}" for name in names))
        if sigma == 0:
            shuffled_scores = [trial["shuffled anchors"] for trial in trials]
    print(f"Shuffled anchors at sigma = 0, range across worlds: {min(shuffled_scores):.3f} to {max(shuffled_scores):.3f}")
    tests.test_edit_transport_controls(transport_edit, edit_landing_accuracy)

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # "a" to "e"
        "Q3": "",  # "a" to "e"
        "Q4": "",  # "a" to "e"
    }
    my_reasons = {  # one sentence each: which result from this lesson are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz
    quiz = Quiz({
        "Q1": Interval("c", points=3),
        "Q2": Interval("d", points=2),
        "Q3": Interval("b", points=3),
        "Q4": Interval("a", points=2),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    started = time.perf_counter()
    Pi_narrow = utils.ring_world(NARROW_TILT)
    q1_values = [
        misalignment_and_bound(Pi_narrow, utils.perturb_positives(Pi_narrow, 3e-3, utils.marginal_preserving_noise(N_STATES, seed)), 1)[0]
        for seed in range(50)
    ]
    q1_value = float(np.mean(q1_values))
    print(f"Q1: narrow gap, eps = 0.003, mean misalignment over 50 nudge patterns: {q1_value:.3f} (single draws {min(q1_values):.3f} to {max(q1_values):.3f})")
    print(f"    seeds 0 and 6: {q1_values[0]:.3f}, {q1_values[6]:.3f}. Even and odd means: {np.mean(q1_values[::2]):.3f}, {np.mean(q1_values[1::2]):.3f}")
    
    Pi_wide = utils.ring_world(WIDE_TILT)
    p_wide = Pi_wide.sum(1)
    q2 = {}
    for k, other in [(2, 6), (1, 6), (2, 12)]:
        merged, index = utils.merge_states(Pi_wide, 0, other)
        q2[(k, other)] = misalignment_and_bound(Pi_wide, utils.lift_merged_kernel(merged, index, p_wide), k)[0]
    q2_value = q2[(2, 6)]
    print(f"Q2: merge state 0 with state 6, k = 2: {q2_value:.3f}; with k = 1: {q2[(1, 6)]:.3f}; merge with state 12, k = 2: {q2[(2, 12)]:.3f}")
    
    Pi_tied = utils.ring_world(TIED_TILT)
    _, mu_tied = spectral_embedding(Pi_tied, 2)
    q3_gap = float(mu_tied[2] - mu_tied[3])
    q3_k2 = [
        misalignment_and_bound(Pi_tied, utils.perturb_positives(Pi_tied, 1e-3, utils.marginal_preserving_noise(N_STATES, seed)), 2)[0]
        for seed in range(20)
    ]
    q3_k1 = [
        misalignment_and_bound(Pi_tied, utils.perturb_positives(Pi_tied, 1e-3, utils.marginal_preserving_noise(N_STATES, seed)), 1)[0]
        for seed in range(20)
    ]
    q3_value = float(np.mean(q3_k2))
    print(f"Q3: tied world, mu_2 - mu_3 = {q3_gap:.3f}; mean misalignment over 20 nudge patterns, k = 2: {q3_value:.3f} ({min(q3_k2):.3f} to {max(q3_k2):.3f}); k = 1: {np.mean(q3_k1):.3f}")
    
    Pi2 = utils.ring_world(WIDE_TILT)
    Pi1 = utils.perturb_positives(Pi2, 3e-5, utils.marginal_preserving_noise(N_STATES))
    (err_old, bound_old), (err_new, bound_new) = misalignment_and_bound(Pi1, Pi2, 1), misalignment_and_bound(2 * Pi1 - Pi2, Pi2, 1)
    q4_value = 100 * err_new / bound_new
    print(f"Q4: bound {bound_old:.5f} -> {bound_new:.5f}, ratio {bound_new / bound_old:.3f}; measured misalignment {err_old:.5f} -> {err_new:.5f}, ratio {err_new / err_old:.3f}; new error / new bound: {q4_value:.2f}%")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    
    utils.plot_quiz_runs(
        q1={"per nudge pattern": q1_values, "mean": [q1_value]},
        q2={"state 6, k = 2": [q2_value], "state 6, k = 1": [q2[(1, 6)]], "state 12, k = 2": [q2[(2, 12)]]},
        q3={"k = 2": q3_k2, "mean (2)": [q3_value], "k = 1": q3_k1, "mean (1)": [np.mean(q3_k1)]},
        q4={"original": [100 * err_old / bound_old], "doubled": [q4_value]},
    )
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.30, 0.55, 0.85, 1.10], "Q2": [0.01, 0.25, 0.50, 1.0],
             "Q3": [0.01, 0.30, 0.60, 1.0], "Q4": [5, 10, 25, 50]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q3": q3_value, "Q4": q4_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    print(f"whole notebook so far: {time.perf_counter() - run_started:.0f} s")

# %%
