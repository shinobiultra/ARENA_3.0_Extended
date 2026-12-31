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
    N_STATES, NARROW_TILT, TIED_TILT, WIDE_TILT, make_generator,
)

if MAIN:
    plt.style.use("seaborn-v0_8-whitegrid")
    run_started = time.perf_counter()

# %%

if MAIN:
    town_1 = utils.ring_world(tilt=0.25)  # A-B and C-D links have weight 0.1 * (1 + tilt), B-C and D-A links 0.1 * (1 - tilt)
    town_2 = utils.ring_world(tilt=0.0)
    print("town 1, weights of house 0 with houses 1, 6, 12, 18:", [round(156 * float(town_1[0, z]), 3) for z in (1, 6, 12, 18)])
    print("town 2, weights of house 0 with houses 1, 6, 12, 18:", [round(156 * float(town_2[0, z]), 3) for z in (1, 6, 12, 18)])
    utils.plot_world(town_1)

# %%

def population_prediction_loss(Phi1: Tensor, Phi2: Tensor, Pi: Tensor) -> Tensor:
    """The JEPA population loss with an identity predictor: `sum_{z,z'} Pi[z,z'] |Phi1(z) - Phi2(z')|^2`."""
    d2 = t.cdist(Phi1.double(), Phi2.double()).square()
    return (Pi.double() * d2).sum()


if MAIN:
    tests.test_population_prediction_loss(population_prediction_loss)

# %%

if MAIN:
    rings = {}
    for name, Pi in [("town 1", town_1), ("town 2", town_2)]:
        observers = [utils.train_jepa(Pi, 1, seed, population_prediction_loss) for seed in range(4)]
        rings[name] = [(Phi, float(population_prediction_loss(Phi, Phi, Pi))) for Phi in observers]
        for seed, (Phi, loss) in enumerate(rings[name]):
            numbers = Phi[:, 0] * Phi[0, 0].sign()
            print(f"{name}, start {seed}: loss {loss:.6f}, numbers of houses 0, 6, 12, 18 (one per group): {[round(float(numbers[z]), 2) for z in (0, 6, 12, 18)]}")
    utils.plot_rings(rings)

# %%

def validate_positive_kernel(Pi: Tensor, atol: float = 1e-8) -> Tensor:
    """Check that `Pi` is a joint distribution over positive pairs and return its marginal `p = Pi.sum(1)`."""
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


def normalized_pair_operator(Pi: Tensor) -> Tensor:
    """`K = D^{-1/2} Pi D^{-1/2}` with `D = diag(p)`: the pair table with the frequency of the houses divided out."""
    p = validate_positive_kernel(Pi)
    s = p.rsqrt()
    return Pi.double() * s[:, None] * s[None, :]


if MAIN:
    tests.test_normalized_pair_operator(normalized_pair_operator)

# %%

def spectral_embedding(Pi: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """The best whitened embedding `Phi = (v_1, ..., v_k) / sqrt(p)` and all eigenvalues of K, descending (`mu_0 = 1` first).

    The constant direction `v_0 = sqrt(p)` is dropped. Each column's sign is fixed (largest entry positive).
    """
    K = normalized_pair_operator(Pi)
    n = K.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"need 1 <= k < {n}, got k = {k}")
    mu, V = t.linalg.eigh(K)
    mu, V = mu.flip(0), V.flip(1)  # descending
    if float(mu[1]) >= 1 - 1e-9:
        raise ValueError("cannot isolate the constant direction: check for disconnected components")
    p = Pi.double().sum(1)
    Phi = V[:, 1 : k + 1] / p.sqrt()[:, None]
    signs = t.sign(Phi.gather(0, Phi.abs().argmax(0, keepdim=True)))
    return Phi * signs, mu


if MAIN:
    tests.test_spectral_embedding(spectral_embedding)

# %%

if MAIN:
    for name, Pi in [("town 1", town_1), ("town 2", town_2)]:
        _, mu = spectral_embedding(Pi, 1)
        trained = [loss for _, loss in rings[name]]
        print(f"{name}: mu_0 to mu_3 = {[round(float(m), 4) for m in mu[:4]]}   2 (1 - mu_1) = {float(2 * (1 - mu[1])):.6f}   trained losses {min(trained):.6f} to {max(trained):.6f}")
    print(f"collapsed embedding, every house at 0: loss {float(population_prediction_loss(t.zeros(N_STATES, 1), t.zeros(N_STATES, 1), town_1)):.6f}")

# %%

def weighted_procrustes(Phi1: Tensor, Phi2: Tensor, p: Tensor) -> Tensor:
    """`Q` in O(k) minimising `sum_z p(z) |Phi1(z) - Q Phi2(z)|^2` (rows are states, so `Phi1 ~ Phi2 @ Q.T`)."""
    w = p.double().sqrt()[:, None]
    U, _, Vh = t.linalg.svd((w * Phi2.double()).T @ (w * Phi1.double()))
    return (U @ Vh).T


def misalignment(Phi1: Tensor, Phi2: Tensor, p: Tensor) -> float:
    """The p-weighted RMS distance between two embeddings after the best rotation of the second one."""
    Q = weighted_procrustes(Phi1, Phi2, p)
    return float((p.double() * (Phi1.double() - Phi2.double() @ Q.T).square().sum(1)).sum().sqrt())


if MAIN:
    tests.test_weighted_procrustes(weighted_procrustes)
    tests.test_misalignment(misalignment)

# %%

if MAIN:
    towns = {"wide": utils.ring_world(WIDE_TILT), "narrow": utils.ring_world(NARROW_TILT), "tied": utils.ring_world(TIED_TILT)}
    p = validate_positive_kernel(towns["wide"])  # every house has marginal 1/24, in all three towns
    agreement = {}
    print(f"{'town':<7} {'mu_1 - mu_2':>11} {'lowest loss':>12} {'worst trained loss':>19} {'largest error between two observers':>36}")
    for name, Pi in towns.items():
        observers = [utils.train_jepa(Pi, 1, seed, population_prediction_loss) for seed in range(6)]
        _, mu = spectral_embedding(Pi, 1)
        losses = [float(population_prediction_loss(Phi, Phi, Pi)) for Phi in observers]
        agreement[name] = [misalignment(observers[i], observers[j], p) for i in range(6) for j in range(i + 1, 6)]
        print(f"{name:<7} {float(mu[1] - mu[2]):>11.4f} {float(2 * (1 - mu[1])):>12.6f} {max(losses):>19.6f} {max(agreement[name]):>36.4f}")
    utils.plot_agreement(agreement)

# %%

def needle(Phi: Tensor, splits: Tensor, p: Tensor) -> Tensor:
    """The p-weighted correlations of a one-dimensional embedding with the two splits, `[2]`, first coordinate >= 0."""
    coordinates = (p[:, None] * Phi * splits).sum(0)
    return -coordinates if coordinates[0] < 0 else coordinates


if MAIN:
    tests.test_needle(needle)

# %%

if MAIN:
    SPLITS = utils.two_splits()
    PILES = (1_000, 10_000, 100_000, 1_000_000)
    tables = {town: {n: [utils.sample_pairs(Pi, n, seed) for seed in range(50)] for n in PILES} for town, Pi in towns.items()}
    needles = {
        town: {n: t.stack([needle(spectral_embedding(table, 1)[0], SPLITS, p) for table in by_size[n]]) for n in PILES}
        for town, by_size in tables.items()
    }
    print(f"{'town':<7} {'pairs each':>10} {'median angle':>13} {'shortest needle':>16} {'median ||K_hat - K||_2':>23}")
    for town, Pi in towns.items():
        for n in PILES:
            x, y = needles[town][n].T
            angle = t.rad2deg(t.atan2(y, x)).abs().median()
            noise = np.median([float(t.linalg.matrix_norm(normalized_pair_operator(table) - normalized_pair_operator(Pi), 2)) for table in tables[town][n]])
            print(f"{town:<7} {n:>10,} {float(angle):>12.1f}° {float(needles[town][n].norm(dim=1).min()):>16.3f} {noise:>23.4f}")
    utils.plot_needles(needles)

# %%

def count_arrow(G: Tensor) -> Tensor:
    """The arrow `[x, y]` whose direction is twice the needle's angle, from the `[4, 4]` table of group shares."""
    A, B, C, D = range(4)
    share = G + G.T  # share[A, B]: pairs that join A and B, in either order
    x = share[A, B] + share[C, D] - share[B, C] - share[D, A]
    y = 2 * (share[B, D] - share[A, C])
    return t.stack([x, y])


def needle_angle(arrow: Tensor) -> float:
    """The predicted needle angle in degrees, in [-90, 90]: half the angle of the arrow."""
    return math.degrees(math.atan2(float(arrow[1]), float(arrow[0]))) / 2


if MAIN:
    tests.test_count_arrow(count_arrow)
    tests.test_needle_angle(needle_angle)

# %%

if MAIN:
    def count_row(name: str, table: Tensor) -> str:
        """The pair counts of a table, per 10,000 pairs, and the needle angle that they predict."""
        G = utils.group_shares(table)
        share = 10_000 * (G + G.T)  # both orders
        numbers = (share[0, 1] + share[2, 3], share[1, 2] + share[3, 0], share[1, 3], share[0, 2])
        return f"{name:>10}" + "".join(f"{float(number):>9.0f}" for number in numbers) + f"{needle_angle(count_arrow(G)):>17.1f}°"
    
    print(f"{'table of':>10}{'AB + CD':>9}{'BC + DA':>9}{'BD':>9}{'AC':>9}{'predicted angle':>18}{'measured angle':>17}")
    for seed in range(3):
        x, y = needles["narrow"][10_000][seed]
        print(count_row(f"observer {seed}", tables["narrow"][10_000][seed]) + f"{math.degrees(math.atan2(y, x)):>16.1f}°")
    print(count_row("true town", towns["narrow"]))

# %%

if MAIN:
    arrows = {town: {n: t.stack([count_arrow(utils.group_shares(table)) for table in tables[town][n]]) for n in PILES} for town in towns}
    print(f"{'town':<7} {'x in the true town':>19}   error of the predicted angle (median, 90th percentile) with")
    print(" " * 30 + "".join(f"{n:>13,} pairs" for n in PILES))
    for town, Pi in towns.items():
        row = ""
        for n in PILES:
            measured = t.rad2deg(t.atan2(needles[town][n][:, 1], needles[town][n][:, 0]))
            predicted = t.tensor([needle_angle(arrow) for arrow in arrows[town][n]], dtype=t.float64)
            gap = ((measured - predicted + 90) % 180 - 90).abs()  # needles at -90 and +90 degrees are the same
            row += f"{float(gap.median()):>9.1f}°, {float(gap.quantile(0.9)):>5.1f}°"
        print(f"{town:<7} {float(count_arrow(utils.group_shares(Pi))[0]):>19.5f}    {row}")
    # How bad can the prediction get? 400 observers of the narrow town with 10,000 pairs each.
    misses, lengths = [], []
    for seed in range(400):
        table = utils.sample_pairs(towns["narrow"], 10_000, seed)
        x, y = needle(spectral_embedding(table, 1)[0], SPLITS, p)
        arrow = count_arrow(utils.group_shares(table))
        misses.append(abs((math.degrees(math.atan2(y, x)) - needle_angle(arrow) + 90) % 180 - 90))
        lengths.append(10_000 * float(arrow.norm()))
    misses, lengths = np.array(misses), np.array(lengths)
    print(f"400 observers, narrow, 10,000 pairs: median {np.median(misses):.1f}°, 90th percentile {np.quantile(misses, 0.9):.1f}°, more than 5° off {(misses > 5).mean():.1%}, worst {misses.max():.0f}°")
    print(f"median arrow length (pairs per 10,000): {np.median(lengths[misses > 5]):.0f} where the prediction is more than 5° off, {np.median(lengths[misses <= 5]):.0f} elsewhere, {lengths[misses.argmax()]:.1f} for the worst one")
    utils.plot_arrow_clouds(arrows, needles)

# %%

def direction_error(K1: Tensor, K2: Tensor) -> float:
    """The RMS error between the one-dimensional observers of two operators (your `misalignment`, computed from K directly)."""
    u1, u2 = (t.linalg.eigh(K).eigenvectors[:, -2] for K in (K1, K2))  # the last column is the constant direction
    return float((2 - 2 * (u1 @ u2).abs()).clamp_min(0).sqrt())


def patch_block(K_to: Tensor, K_from: Tensor, axes: Tensor) -> Tensor:
    """`K_to` with its block along the orthonormal columns of `axes` replaced by the block of `K_from`."""
    difference = axes.T @ (K_from - K_to) @ axes
    return K_to + axes @ difference @ axes.T


def patching_errors(K1: Tensor, K2: Tensor, K_other: Tensor, axes: Tensor) -> dict[str, float]:
    """How far observer 1 is from observer 2 after each of four patches."""
    return {
        "no patch": direction_error(K1, K2),
        "block": direction_error(patch_block(K1, K2, axes), K2),
        "wrong donor": direction_error(patch_block(K1, K_other, axes), K2),
        "everything else": direction_error(patch_block(K2, K1, axes), K2),
    }


if MAIN:
    tests.test_patch_block(patch_block)
    tests.test_patching_errors(patching_errors)

# %%

if MAIN:
    AXES = SPLITS * p.sqrt()[:, None]  # columns of length 1
    first, second = (
        [normalized_pair_operator(utils.sample_pairs(towns["narrow"], 10_000, start + seed)) for seed in range(200)] for start in (0, 1000)
    )
    results = [patching_errors(first[i], second[i], second[(i + 1) % 200], AXES) for i in range(200)]
    patching = {name: [result[name] for result in results] for name in results[0]}
    for name, values in patching.items():
        low, middle, high = np.quantile(values, [0.1, 0.5, 0.9])
        print(f"{name:<16} median error {middle:.3f}   (10 to 90%: {low:.3f} to {high:.3f})")

# %%

if MAIN:
    def block_parts(K: Tensor) -> tuple[float, float, float]:
        """The three numbers of the block, written as the mean m and the length and angle of the arrow."""
        M = AXES.T @ K @ AXES
        x, y = float(M[0, 0] - M[1, 1]) / 2, float(M[0, 1])
        return float(M.trace()) / 2, math.hypot(x, y), math.atan2(y, x)
    
    def block_from(m: float, length: float, angle: float) -> Tensor:
        """A 24 x 24 matrix with this block, and zeros everywhere else."""
        x, y = length * math.cos(angle), length * math.sin(angle)
        return AXES @ t.tensor([[m + x, y], [y, m - x]], dtype=t.float64) @ AXES.T
    
    smaller = {"only the angle": [], "m and the length": [], "block, repaired": []}
    negative = self_pairs = 0
    for K1, K2 in zip(first, second):
        (m1, length1, angle1), (m2, length2, angle2) = block_parts(K1), block_parts(K2)
        smaller["only the angle"].append(direction_error(patch_block(K1, block_from(m1, length1, angle2), AXES), K2))
        smaller["m and the length"].append(direction_error(patch_block(K1, block_from(m2, length2, angle1), AXES), K2))
        table = patch_block(K1, K2, AXES) / 24  # from K back to a table of pairs
        negative += float(table.min()) < -1e-12
        self_pairs += float(table.diagonal().abs().max()) > 1e-12
        repaired = table.clamp_min(0).fill_diagonal_(0)
        repaired = utils.fit_marginal((repaired + repaired.T) / 2, p)
        smaller["block, repaired"].append(direction_error(normalized_pair_operator(repaired), K2))
    for name, values in {"no patch": patching["no patch"], "block": patching["block"], **smaller}.items():
        low, middle, high = np.quantile(values, [0.1, 0.5, 0.9])
        print(f"{name:<16} median error {middle:.3f}   (10 to 90%: {low:.3f} to {high:.3f})")
    print(f"before the repair: {negative} of 200 tables have a negative entry, {self_pairs} pair a house with itself")
    figure = {"no patch": patching["no patch"], "block": patching["block"], "only the\nangle": smaller["only the angle"],
              "m and the\nlength": smaller["m and the length"], "wrong donor": patching["wrong donor"], "everything\nelse": patching["everything else"]}
    utils.plot_patching(figure, "Narrow town, 10,000 pairs each: what makes observer 1 agree with observer 2?")

# %%

def misalignment_and_bound(Pi1: Tensor, Pi2: Tensor, k: int) -> tuple[float, float]:
    """Measured misalignment and Eq. 3's bound for two observers of one world.

    Returns `(min_Q (E_p |Phi1 - Q Phi2|^2)^{1/2}, 2 sqrt(2) / delta * min(sqrt(k) |K1 - K2|_2, |K1 - K2|_F))`, with
    `delta = mu_k - mu_{k+1}` of `K2`. The bound is `inf` for `delta <= 1e-12`. Raises ValueError if the marginals differ.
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
    error = misalignment(Phi1, Phi2, p1)
    delta = float(mu2[k] - mu2[k + 1])
    diff = normalized_pair_operator(Pi1) - normalized_pair_operator(Pi2)
    norm = min(math.sqrt(k) * float(t.linalg.matrix_norm(diff, 2)), float(t.linalg.matrix_norm(diff, "fro")))
    bound = 2 * math.sqrt(2) / delta * norm if delta > 1e-12 else float("inf")
    return error, bound


if MAIN:
    tests.test_misalignment_and_bound(misalignment_and_bound)
    tests.test_bound_on_random_worlds(misalignment_and_bound)

# %%

def worst_change(Pi: Tensor) -> Tensor:
    """A valid table with the marginal of `Pi` whose one-dimensional observer uses at least 95% of Eq. 3's bound."""
    x = float(count_arrow(utils.group_shares(Pi))[0])
    moved = 1.01 * x / 2  # share of all pairs to move from AB and CD to BC and DA: x falls by twice this share
    A, B, C, D = range(4)
    change = t.zeros(4, 4, dtype=t.float64)
    for i, j, sign in [(A, B, -1), (C, D, -1), (B, C, 1), (D, A, 1)]:
        change[i, j] = change[j, i] = sign * moved / 4  # each share is split over two links and two orders
    return utils.add_links(Pi, change)


if MAIN:
    tests.test_worst_change(worst_change)

# %%

if MAIN:
    SWEEP = (1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000)
    sweeps = {}
    print("median error (10 to 90%), median bound, largest error / bound")
    for town, Pi in towns.items():
        sweeps[town] = {"pairs": list(SWEEP), "errors": [], "bounds": []}
        for n in SWEEP:
            runs = [misalignment_and_bound(utils.sample_pairs(Pi, n, seed), utils.sample_pairs(Pi, n, 1000 + seed), 1) for seed in range(100)]
            errors, bounds = map(list, zip(*runs))
            sweeps[town]["errors"].append(errors)
            sweeps[town]["bounds"].append(bounds)
            low, middle, high = np.quantile(errors, [0.1, 0.5, 0.9])
            print(f"{town:<7} {n:>11,} pairs: error {middle:.3f} ({low:.3f} to {high:.3f}), bound {np.median(bounds):>7.3f}, largest share {max(e / b for e, b in runs):.2f}")
    aimed = {}
    for town in ("wide", "narrow"):
        changed = worst_change(towns[town])
        aimed[f"your change, {town}"] = error, bound = misalignment_and_bound(changed, towns[town], 1)
        moved = float((changed - towns[town]).clamp_min(0).sum())
        print(f"designed change, {town}: move {1e4 * moved:.1f} of 10,000 pairs, error {error:.3f}, bound {bound:.3f}, share {error / bound:.2f}")
    utils.plot_error_and_bound(sweeps, aimed)

# %%

if MAIN:
    Pi = towns["wide"]
    for other in (1, 12):
        merged, index = utils.merge_states(Pi, 0, other)
        lifted = utils.lift_merged_kernel(merged, index, Pi.sum(1))
        err, bound = misalignment_and_bound(Pi, lifted, 1)
        size = float(t.linalg.matrix_norm(normalized_pair_operator(Pi) - normalized_pair_operator(lifted), 2))
        x, y = needle(spectral_embedding(lifted, 1)[0], SPLITS, p)
        G = utils.group_shares(lifted)
        print(f"confuse houses 0 and {other:>2}: error {err:.3f}, ||K1 - K2||_2 = {size:.3f}, Eq. 3 bound {bound:.2f}")
        print(f"    share of A-C pairs {100 * float(G[0, 2] + G[2, 0]):.1f}%, the needle turns by {abs(math.degrees(math.atan2(y, x))):.1f}°, predicted from the counts {abs(needle_angle(count_arrow(G))):.1f}°")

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
    for shared in (0.0, 0.5, 0.65, 0.7, 0.8):
        Pi, state, nuisance = utils.nuisance_world(Pi_state, 4, shared)
        Phi, mu = spectral_embedding(Pi, 3)
        nuisance_r2, state_r2 = nuisance_share(Phi, nuisance, state, Pi.sum(1))
        print(f"shared = {shared:<4}: eigenvalues mu_1..mu_6 = {[round(float(m), 3) for m in mu[1:7]]}; "
              f"share on colour {nuisance_r2:.3f}, on house {state_r2:.3f}")

# %%

def cross_modal_error(Phi1: Tensor, house1: Tensor, p1: Tensor, Phi2: Tensor, house2: Tensor, p2: Tensor) -> float:
    """RMS distance, after the best rotation, between the embeddings of two observations of one house with independent nuisances."""
    n_houses, k = int(house1.max()) + 1, Phi1.shape[1]

    def house_means(Phi: Tensor, house: Tensor, p: Tensor) -> tuple[Tensor, Tensor]:
        p_house = t.zeros(n_houses, dtype=t.float64).index_add(0, house, p.double())
        sums = t.zeros(n_houses, k, dtype=t.float64).index_add(0, house, p.double()[:, None] * Phi.double())
        return sums / p_house[:, None], p_house

    means1, p_house = house_means(Phi1, house1, p1)
    means2, _ = house_means(Phi2, house2, p2)
    C = (p_house[:, None] * means1).T @ means2
    lengths = (p1 * Phi1.double().square().sum(1)).sum() + (p2 * Phi2.double().square().sum(1)).sum()
    return float((lengths - 2 * t.linalg.svdvals(C).sum()).clamp_min(0).sqrt())


if MAIN:
    tests.test_cross_modal_error(cross_modal_error)

# %%

if MAIN:
    PAIR_COUNTS = (3_000, 10_000, 100_000, 1_000_000, 10_000_000)
    Pi_text, house_text, _ = utils.nuisance_world(Pi_state, 4, 0.0)  # good views: nothing but the house is shared
    p_text = Pi_text.sum(1)
    
    def modality_gap(Pi_photo: Tensor, Pi_description: Tensor, house_photo: Tensor) -> float:
        """The error between the best photo observer and the best description observer for two tables of pairs."""
        photo, description = spectral_embedding(Pi_photo, 3)[0], spectral_embedding(Pi_description, 3)[0]
        return cross_modal_error(photo, house_photo, Pi_photo.sum(1), description, house_text, p_text)
    
    gaps, floors = {}, {}
    print(f"{'colour copied':>13} " + "".join(f"{n:>12,}" for n in PAIR_COUNTS) + f"{'exact tables':>14}{'squared':>9}")
    for shared in (0.0, 0.5, 0.65, 0.7, 0.8):
        Pi_photo, house_photo, _ = utils.nuisance_world(Pi_state, 4, shared)
        gaps[shared] = [
            [modality_gap(utils.sample_pairs(Pi_photo, n, seed), utils.sample_pairs(Pi_text, n, 1000 + seed), house_photo) for seed in range(30)]
            for n in PAIR_COUNTS
        ]
        floors[shared] = modality_gap(Pi_photo, Pi_text, house_photo)
        print(f"{shared:>13.0%} " + "".join(f"{np.median(errors):>12.3f}" for errors in gaps[shared]) + f"{floors[shared]:>14.3f}{floors[shared] ** 2:>9.2f}")
    utils.plot_modality_gap(PAIR_COUNTS, gaps, floors)

# %%

def anchor_accuracy(Phi_src: Tensor, Phi_tgt: Tensor, p: Tensor, anchors: Tensor, partners: Tensor) -> float:
    """Fit a rotation from source rows `anchors` to target rows `partners`. How often is another state's nearest target row its own?"""
    n, k = Phi_src.shape
    if len(anchors) < k:
        raise ValueError(f"need at least k = {k} anchors to fix a rotation, got {len(anchors)}")
    Q = weighted_procrustes(Phi_tgt[partners], Phi_src[anchors], p[anchors])
    others = t.tensor([state for state in range(n) if state not in set(anchors.tolist())])
    nearest = t.cdist(Phi_src[others].double() @ Q.T, Phi_tgt.double()).argmin(1)
    return float((nearest == others).double().mean())


if MAIN:
    tests.test_anchor_accuracy(anchor_accuracy)

# %%

if MAIN:
    mapped = {}
    print(f"{'sigma':>6}{'3 anchors':>11}{'4':>7}{'8':>7}{'16':>7}{'shuffled':>10}{'median misalignment':>21}{'correlation with accuracy':>27}")
    for sigma in (0.0, 0.1, 0.2, 0.4):
        table, errors = [], []
        for seed in range(30):
            Pi1, Pi2 = utils.edit_world_pair(seed, 30, sigma)
            generator = make_generator(seed + 1)
            source, target = spectral_embedding(Pi1, 3)[0], spectral_embedding(Pi2, 3)[0] @ utils.random_rotation(3, generator)
            weights, order = Pi1.sum(1), t.randperm(30, generator=generator)
            row = [anchor_accuracy(source, target, weights, order[:n], order[:n]) for n in (3, 4, 8, 16)]
            table.append([*row, anchor_accuracy(source, target, weights, order[:8], order[:8].roll(1))])
            errors.append(misalignment(target, source, weights))
        mapped[sigma] = (errors, [row[2] for row in table])
        means = np.mean(table, axis=0)
        correlation = f"{np.corrcoef(*mapped[sigma])[0, 1]:.2f}" if sigma else "-"
        print(f"{sigma:>6}{means[0]:>11.2f}{means[1]:>7.2f}{means[2]:>7.2f}{means[3]:>7.2f}{means[4]:>10.2f}{np.median(errors):>21.2f}{correlation:>27}")
    utils.plot_anchor_accuracy(mapped)

# %%

if MAIN:
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",  # "a" to "e"
        "Q3": "",  # "a" to "e"
        "Q4": "",  # "a" to "e"
        "Q5": "",  # "a" to "e"
    }
    my_reasons = {  # one sentence each: which result from this lesson are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz
    quiz = Quiz({
        "Q1": Interval("c", points=2),
        "Q2": Interval("e", points=2),
        "Q3": Interval("a", points=2),
        "Q4": Interval("d", points=2),
        "Q5": Interval("b", points=2),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    from bisect import bisect_right
    
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    def separate_piles(Pi: Tensor, n_pairs: int, k: int, n_runs: int = 100) -> list[float]:
        """Errors between pairs of observers whose piles were drawn separately."""
        return [misalignment_and_bound(utils.sample_pairs(Pi, n_pairs, seed), utils.sample_pairs(Pi, n_pairs, 1000 + seed), k)[0] for seed in range(n_runs)]
    
    started = time.perf_counter()
    q1 = separate_piles(utils.ring_world(0.04), 10_000, 1)
    print(f"Q1: tilt 0.04, 10,000 pairs, k = 1: median {np.median(q1):.3f} (even seeds {np.median(q1[::2]):.3f}, odd seeds {np.median(q1[1::2]):.3f})")
    q2 = {}
    for other, k in [(6, 2), (6, 1), (12, 2)]:
        merged, index = utils.merge_states(towns["wide"], 0, other)
        q2[(other, k)] = misalignment_and_bound(towns["wide"], utils.lift_merged_kernel(merged, index, towns["wide"].sum(1)), k)[0]
    print(f"Q2: confuse 0 and 6: k = 2 {q2[(6, 2)]:.3f}, k = 1 {q2[(6, 1)]:.3f}. Confuse 0 and 12, k = 2: {q2[(12, 2)]:.3f}")
    q3 = {k: separate_piles(towns["tied"], 10_000, k) for k in (1, 2, 3)}
    wide_two = separate_piles(towns["wide"], 10_000, 2)
    print(f"Q3: tied town, 10,000 pairs: " + ", ".join(f"k = {k} median {np.median(v):.3f}" for k, v in q3.items())
          + f" (k = 2: even seeds {np.median(q3[2][::2]):.3f}, odd seeds {np.median(q3[2][1::2]):.3f}). Wide town, k = 2: {np.median(wide_two):.3f}")
    q4 = [misalignment_and_bound(*utils.sample_overlapping_pairs(towns["tied"], 9_000, 1_000, seed), 1)[0] for seed in range(400)]
    print(f"Q4: tied town, 9,000 of 10,000 pairs shared: median {np.median(q4):.3f} (even seeds {np.median(q4[::2]):.3f}, odd seeds {np.median(q4[1::2]):.3f})")
    x = float(count_arrow(utils.group_shares(towns["narrow"]))[0])
    up = utils.push_arrow_up(towns["narrow"], 1.01 * x)
    half = towns["narrow"] + 0.5 * (worst_change(towns["narrow"]) - towns["narrow"])
    q5, q5_bound = misalignment_and_bound(up, towns["narrow"], 1)
    q5_half, _ = misalignment_and_bound(half, towns["narrow"], 1)
    moved = 10_000 * float((up - towns["narrow"]).clamp_min(0).sum())
    print(f"Q5: push up by 1.01 x: {moved:.1f} of 10,000 pairs moved, error {q5:.3f}, bound {q5_bound:.3f}. Half of the push to the left: error {q5_half:.3f}")
    print(f"key runs took {time.perf_counter() - started:.0f} s")
    
    utils.plot_quiz_runs([
        ("Q1. Tilt 0.04", {"10,000 pairs": q1}),
        ("Q2. Confuse two houses, wide", {"0, 6\nk = 1": [q2[(6, 1)]], "0, 6\nk = 2": [q2[(6, 2)]], "0, 12\nk = 2": [q2[(12, 2)]]}),
        ("Q3. Tied town, 10,000 pairs", {f"k = {k}": v for k, v in q3.items()}),
        ("Q4. Tied town, k = 1", {"separate\npiles": q3[1], "90%\nshared": q4}),
        ("Q5. One push, narrow town", {"left,\nhalf": [q5_half], "up": [q5], "left": [aimed["your change, narrow"][0]]}),
    ])
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.05, 0.2, 0.5, 0.9], "Q2": [0.05, 0.15, 0.3, 0.45], "Q3": [0.2, 0.4, 0.7, 1.0],
             "Q4": [0.02, 0.05, 0.1, 0.2], "Q5": [0.2, 0.5, 0.9, 1.3]}
    measured = {"Q1": np.median(q1), "Q2": q2[(6, 2)], "Q3": np.median(q3[2]), "Q4": np.median(q4), "Q5": q5}
    for name, value in measured.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, but {value:.4g} falls in interval {letter}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})
    print(f"whole notebook so far: {time.perf_counter() - run_started:.0f} s")

# %%
