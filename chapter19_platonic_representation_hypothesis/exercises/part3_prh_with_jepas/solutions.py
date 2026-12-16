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
    if float(mu[1]) > 1 - 1e-9:
        raise ValueError("the positive-pair graph is disconnected: eigenvalue 1 is repeated")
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
        loss = float(population_prediction_loss(observers[0], observers[0], Pi_w))
        print(f"{name:<7} {utils.describe_world(Pi_w, 1)['eigengap']:>6.3f}   {loss:>12.4f} {float(2 * (1 - mu_w[1])):>13.4f}   {max(pairs):>10.4f} {max(versus_closed):>21.4f}")
    utils.plot_independent_observers(agreement)

# %%

def misalignment_and_bound(Pi1: Tensor, Pi2: Tensor, k: int) -> tuple[float, float]:
    """Measured misalignment and Eq. 3's bound for two observers of one world.

    Returns `(min_Q (E_p |Phi1 - Q Phi2|^2)^{1/2}, 2 sqrt(2) / delta * min(sqrt(k) |K1 - K2|_2, |K1 - K2|_F))`, with
    `delta = mu_k - mu_{k+1}` of `K2`. The bound is `inf` when `delta` is 0. Raises ValueError if the kernels differ in marginal.
    """
    p1, p2 = validate_positive_kernel(Pi1), validate_positive_kernel(Pi2)
    if not t.allclose(p1, p2, atol=1e-9, rtol=0):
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
    Pi = utils.ring_world(WIDE_TILT)
    p = Pi.sum(1)
    for name, other in [("merge states 0 and 1 (same group A)", 1), ("merge states 0 and 12 (across the kept split)", 12)]:
        merged, index = utils.merge_states(Pi, 0, other)
        lifted = utils.lift_merged_kernel(merged, index, p)
        err, bound = misalignment_and_bound(Pi, lifted, 1)
        diff = t.linalg.matrix_norm(normalized_pair_operator(Pi) - normalized_pair_operator(lifted), "fro")
        print(f"{name}: misalignment {err:.3f}, ||K1 - K2||_F = {float(diff):.3f}, Eq. 3 bound {bound:.2f}")
    
    for k in (1, 2):
        Phi, mu = spectral_embedding(Pi, k)
        print(f"k = {k}: loss at the spectral embedding {float(population_prediction_loss(Phi, Phi, Pi)):.4f}, "
              f"at the collapsed embedding {float(population_prediction_loss(t.zeros(N_STATES, k), t.zeros(N_STATES, k), Pi)):.4f}")

# %%

if MAIN:
    def kernel_distance(Pi1: Tensor, Pi2: Tensor) -> float:
        """||K1 - K2||_F of the two observers' normalised pair operators."""
        return float(t.linalg.matrix_norm(normalized_pair_operator(Pi1) - normalized_pair_operator(Pi2), "fro"))
    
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
        sweeps[label] = sweep if tilt != TIED_TILT else {**sweep, "bound": None}
    
    Pi = utils.ring_world(WIDE_TILT)
    marked = {}
    for label, other in [("lossy: merge in group A", 1), ("lossy: merge across the kept split", 12)]:
        merged, index = utils.merge_states(Pi, 0, other)
        lifted = utils.lift_merged_kernel(merged, index, Pi.sum(1))
        err, _ = misalignment_and_bound(Pi, lifted, 1)
        marked[label] = (kernel_distance(Pi, lifted), max(err, 1e-6))  # a misalignment of 0 can't sit on a log axis: drawn at 1e-6
    utils.plot_signature(sweeps, marked)

# %%

def nuisance_share(Phi: Tensor, nuisance_labels: Tensor, state_labels: Tensor, p: Tensor) -> tuple[float, float]:
    """R^2 of the embedding on the nuisance and on the state: the share of its p-weighted variance explained by each label.

    A good pair of views leaves the nuisance share near 0; shared nuisance pushes it towards 1.
    """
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
    tests.test_edit_transport_controls(transport_edit, edit_landing_accuracy)

# %%

if MAIN:
    def transport_trial(seed: int, sigma: float, k: int = 3, n_anchors: int = 8) -> dict[str, float]:
        """One world pair: accuracy of the real map, the shuffled-anchor control, the random-edit control and no transport."""
        Pi1, Pi2 = utils.edit_world_pair(seed, 30, sigma)
        p = Pi1.sum(1)
        Phi_src, _ = spectral_embedding(Pi1, k)
        Phi_tgt, _ = spectral_embedding(Pi2, k)
        generator = make_generator(seed + 1)
        Phi_tgt = Phi_tgt @ utils.random_rotation(k, generator)  # the target's own coordinates are unrelated to the source's
        anchors = t.randperm(30, generator=generator)[:n_anchors]
        start, goal = utils.edit_pairs(30, anchors)
        edit = Phi_src[goal] - Phi_src[start]
        shuffled_target = utils.shuffle_anchor_pairing(Phi_tgt, anchors, generator)
        return {
            "real map": edit_landing_accuracy(Phi_tgt, start, goal, transport_edit(Phi_src, Phi_tgt, anchors, edit, p)),
            "shuffled anchors": edit_landing_accuracy(Phi_tgt, start, goal, transport_edit(Phi_src, shuffled_target, anchors, edit, p)),
            "random edit": edit_landing_accuracy(Phi_tgt, start, goal, transport_edit(Phi_src, Phi_tgt, anchors, utils.random_edit_like(edit, generator), p)),
            "untransported": edit_landing_accuracy(Phi_tgt, start, goal, edit),
        }
    
    print(f"{'sigma':>6}  " + "  ".join(f"{name:>16}" for name in ("real map", "shuffled anchors", "random edit", "untransported")))
    for sigma in (0.0, 0.1, 0.2, 0.4):
        trials = [transport_trial(seed, sigma) for seed in range(10)]
        print(f"{sigma:>6}  " + "  ".join(f"{np.mean([trial[name] for trial in trials]):>16.2f}" for name in trials[0]))

# %%

sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
from quiz import Interval, Quiz, Ranking, Word

# Fill in every answer before you open any Reveal below.
my_answers = {
    "Q1": "",  # "a" to "e"
    "Q2": "",  # "a" to "e"
    "Q3": "",  # "yes" or "no"
    "Q4": "",  # "a" to "e"
}
my_reasons = {  # one sentence each: which result from this lesson are you relying on?
    "Q1": "",
    "Q2": "",
    "Q3": "",
    "Q4": "",
}

# %%

quiz = Quiz({
    "Q1": Interval("c", points=3),
    "Q2": Interval("c", points=2),
    "Q3": Word("yes", points=3, choices=("yes", "no")),
    "Q4": Interval("c", points=2),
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
    q3_answer = "yes" if q3_gap > 0.01 and q3_value < 0.3 else "no"
    print(f"Q3: tied world, mu_2 - mu_3 = {q3_gap:.3f}; mean misalignment over 20 nudge patterns, k = 2: {q3_value:.3f}; k = 1: {np.mean(q3_k1):.3f}")
    
    Pi2 = utils.ring_world(WIDE_TILT)
    Pi1 = utils.perturb_positives(Pi2, 3e-5, utils.marginal_preserving_noise(N_STATES))
    (err_old, bound_old), (err_new, bound_new) = misalignment_and_bound(Pi1, Pi2, 1), misalignment_and_bound(2 * Pi1 - Pi2, Pi2, 1)
    q4_value = bound_new / bound_old
    print(f"Q4: bound {bound_old:.5f} -> {bound_new:.5f}, ratio {q4_value:.3f}; measured misalignment {err_old:.5f} -> {err_new:.5f}, ratio {err_new / err_old:.3f}")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    
    utils.plot_quiz_runs(
        q1={"per nudge pattern": q1_values, "mean": [q1_value]},
        q2={"state 6, k = 2": [q2_value], "state 6, k = 1": [q2[(1, 6)]], "state 12, k = 2": [q2[(2, 12)]]},
        q3={"k = 2, per nudge": q3_k2, "k = 1, per nudge": q3_k1},
        q4={"bound ratio": [q4_value], "measured ratio": [err_new / err_old]},
    )
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.30, 0.55, 0.85, 1.10], "Q2": [0.20, 0.50, 0.80, 1.10], "Q4": [1.5, 1.9, 2.1, 2.5]}
    measured = {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    assert quiz.questions["Q3"].key == q3_answer, f"Q3: the key says {quiz.questions['Q3'].key}, but the runs say {q3_answer}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    print(f"whole notebook so far: {time.perf_counter() - run_started:.0f} s")

# %%
