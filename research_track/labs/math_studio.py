"""Small checks for the optional whiteboard workshops in guides/math_studio.md."""

from argparse import ArgumentParser
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import comb
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING or __package__:
    from . import math_geometry, overlap
else:  # Keep direct runs of python research_track/labs/math_studio.py working.
    import math_geometry
    import overlap


def ridge_svd(x: np.ndarray, y: np.ndarray, penalty: float, rank: int | None = None) -> np.ndarray:
    """Ridge on centered inputs with optional hard truncation before shrinkage."""
    u, sigma, v_transpose = np.linalg.svd(x, full_matrices=False)
    tolerance = np.finfo(sigma.dtype).eps * max(x.shape) * sigma.max(initial=0)
    sigma, u, v_transpose = sigma[:rank], u[:, :rank], v_transpose[:rank]
    denominator = sigma**2 + penalty
    gain = np.divide(
        sigma, denominator, where=(penalty > 0) | (sigma > tolerance), out=np.zeros_like(sigma)
    )
    return v_transpose.T @ (gain * (u.T @ y))


def ridge_demo() -> dict[str, tuple[float, float]]:
    """One weak feature carries the label. Test noise varies independently of both features."""
    nuisance, signal = np.array(list(product([-1, 1], repeat=2))).T
    train = np.column_stack((8 * nuisance, 0.2 * signal))
    scales = np.sqrt((train**2).mean(axis=0))
    n, y, error = np.array(list(product([-1, 1], repeat=3))).T
    test = np.column_stack((12 * n, 0.2 * y))
    noisy_test = test + np.column_stack((np.zeros(len(error)), 0.2 * error))
    models = {
        "Rank-1 PCA": ridge_svd(train, signal, 0.0, rank=1),
        "All directions, OLS": ridge_svd(train, signal, 0.0),
        "Raw ridge": ridge_svd(train, signal, 0.16),
        "Standardized ridge": ridge_svd(train / scales, signal, 0.16) / scales,
    }
    return {
        label: (float(np.mean((test @ w - y) ** 2)), float(np.mean((noisy_test @ w - y) ** 2)))
        for label, w in models.items()
    }


def minimum_cost_edit(
    constraints: np.ndarray, targets: np.ndarray, covariance: np.ndarray
) -> np.ndarray:
    """Minimize the covariance-weighted squared displacement under exact linear constraints."""
    directions = covariance @ constraints.T
    return directions @ np.linalg.solve(constraints @ directions, targets)


def edit_demo() -> dict[str, tuple[float, float, float]]:
    constraints = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    targets = np.array([1.0, 0.0])
    covariance = np.diag([9.0, 1.0, 1.0])
    weighted = minimum_cost_edit(constraints, targets, covariance)
    sham = np.array([-1.0, 1.0, -1.0]) * np.linalg.norm(weighted) / np.sqrt(3)
    edits = {
        "Target only": minimum_cost_edit(constraints[:1], targets[:1], np.eye(3)),
        "Protect, Euclidean": minimum_cost_edit(constraints, targets, np.eye(3)),
        "Protect, covariance": weighted,
        "Norm-matched nullspace sham": sham,
    }
    rows = {}
    for name, shift in edits.items():
        target, protected = constraints @ shift
        cost = shift @ np.linalg.solve(covariance, shift)
        rows[name] = (float(target), float(protected), float(cost))
    return rows


def mechanism_margin(image: np.ndarray, cue: np.ndarray, mediator: np.ndarray) -> np.ndarray:
    """A toy reader with an image- and cue-dependent sensitivity to the mediator."""
    return image + 0.25 * cue + (2 * image - 1 + 0.5 * cue) * mediator


def causal_demo(seed: int = 22, n: int = 100_000) -> dict[str, float]:
    image = np.array([0.0, 1.0])
    no_cue, by_cue = np.zeros(2), np.ones(2)
    quiet = mechanism_margin(image, no_cue, image)
    exposed = mechanism_margin(image, by_cue, image + 2)
    total = exposed - quiet
    swap_off = mechanism_margin(image, no_cue, image + 2) - quiet
    swap_on = exposed - mechanism_margin(image, by_cue, image)
    rng = np.random.default_rng(seed)
    observed_image = rng.integers(0, 2, n)
    observed_cue = rng.random(n) < np.where(observed_image == 0, 0.9, 0.1)
    score = mechanism_margin(observed_image, observed_cue, observed_image + 2 * observed_cue)
    naive = score[observed_cue].mean() - score[~observed_cue].mean()
    standardized = np.mean(
        [
            score[observed_cue & (observed_image == i)].mean()
            - score[~observed_cue & (observed_image == i)].mean()
            for i in (0, 1)
        ]
    )
    return {
        "Total effect at image 0": float(total[0]),
        "Total effect at image 1": float(total[1]),
        "Equal-image paired effect": float(total.mean()),
        "Paired contrast of effects": float(total[1] - total[0]),
        "Mean mediator swap, cue absent": float(swap_off.mean()),
        "Mean mediator swap, cue present": float(swap_on.mean()),
        "Unadjusted observational contrast": float(naive),
        "Standardized observational contrast": float(standardized),
    }


# Each triple gives number of prompts, clean top-token hits, patched top-token hits.
# Source: B05/results/W21.json and the alternating slots in B05/gpt2_circuits.deal.
W21_COUNTS = ((48, 19, 17), (48, 43, 33))


def retention_bounds(
    n: int, clean: int, patch: int, cap: Fraction = Fraction(1)
) -> tuple[int, int]:
    """Inclusive range for shared hits, capping new wins as a share of clean misses."""
    if not (0 <= clean <= n and 0 <= patch <= n and 0 <= cap <= 1):
        raise ValueError("Check totals and cap")
    max_new = min(patch, int(cap * (n - clean)))
    lo, hi = patch - max_new, min(clean, patch)
    if lo > hi:
        raise ValueError("The totals contradict the cap")
    return lo, hi


def slot_bounds(cap: Fraction = Fraction(1)) -> tuple[int, int]:
    """Add the sharp bounds for W21's two independently constrained slots."""
    first, second = (retention_bounds(*group, cap) for group in W21_COUNTS)
    return first[0] + second[0], first[1] + second[1]


def breakpoint_for_majority() -> Fraction:
    """Find the smallest cap consistent with retaining at most half the clean wins."""
    feasible = []
    for n, clean, patch in W21_COUNTS:
        lo, hi = retention_bounds(n, clean, patch)
        feasible.append(range(lo, hi + 1))
    total_clean = sum(clean for _, clean, _ in W21_COUNTS)
    candidates = []
    for counts in product(*feasible):
        if 2 * sum(counts) <= total_clean:
            candidates.append(
                max(
                    Fraction(patch - both, n - clean)
                    for (n, clean, patch), both in zip(W21_COUNTS, counts, strict=True)
                )
            )
    return min(candidates)


def toy_hits(missing_background: tuple[float, float] = (2, 2)) -> tuple[str, str, str]:
    """Clean, damaged and patched wins when the two missing rows have the given backgrounds."""
    h = (1, 1, 1, 1, -1, -1, 1, 1, -1, -1, -1, -1)
    first, second = missing_background
    other = (0, 0, -2, -2, first, second, 0, 0, 0, 0, 0, 2)

    def wins(margins):
        return "".join(str(int(m > 0)) for m in margins)

    return wins(h), wins(b - 3 for b in other), wins(a + b for a, b in zip(h, other, strict=True))


def retention_demo() -> dict[str, tuple[float, float]]:
    """Each pair gives lower and upper endpoints. The cutoff is a fraction."""
    clean, _, patch = toy_hits()
    missing = [i for i in range(6) if clean[i] == "0"]
    observed = sum(int(hit) for i, hit in enumerate(patch) if i not in missing)
    all_hits = patch.count("1")
    threshold = float(breakpoint_for_majority())
    prompts, clean_count, patch_count = (sum(column) for column in zip(*W21_COUNTS, strict=True))
    # The damaged run had zero hits. Subtract the possible overlaps in reverse order.
    lo, hi = retention_bounds(prompts, 0, patch_count)
    return {
        "Pooled": retention_bounds(prompts, clean_count, patch_count),
        "First repeats": retention_bounds(*W21_COUNTS[0]),
        "Second repeats": retention_bounds(*W21_COUNTS[1]),
        "Combined": slot_bounds(),
        "Combined at 50%": slot_bounds(Fraction(1, 2)),
        "Combined at 58%": slot_bounds(Fraction(58, 100)),
        "Combined at 59%": slot_bounds(Fraction(59, 100)),
        "Smallest cap allowing half or fewer": (threshold, threshold),
        "Damaged misses turned into hits": (patch_count - hi, patch_count - lo),
        "Toy hits before reveal": (observed, observed + len(missing)),
        "Toy hits under 50% per slot": (observed, observed + len(missing) // 2),
        "Toy hits after reveal": (all_hits, all_hits),
    }


def gradient_estimators(counts: np.ndarray, p: float, group: int) -> dict[str, np.ndarray]:
    """Group-average score estimates for binary action, reward equal to action, and a logit."""
    if group < 2:
        raise ValueError("Leave-one-out centering requires at least two actions per group.")
    mean = counts / group
    variance = mean * (1 - mean)
    raw = mean * (1 - p)
    return {
        "Raw score": raw,
        "Expected-reward baseline": raw - p * (mean - p),
        "Score-weighted baseline": raw - (1 - p) * (mean - p),
        "Inclusive centering": variance,
        "Leave-one-out centering": variance * group / (group - 1),
        "Inclusive centering + SD": np.sqrt(variance),
    }


def gradient_demo(
    p: float = 0.8, group: int = 4, seed: int = 33
) -> dict[str, tuple[float, float, float]]:
    """Use exact binomial weights and independently sampled count frequencies."""
    counts = np.arange(group + 1)
    probability = np.array([comb(group, int(k)) * p**k * (1 - p) ** (group - k) for k in counts])
    simulated = np.random.default_rng(seed).binomial(group, p, 60_000)
    empirical_probability = np.bincount(simulated, minlength=group + 1) / len(simulated)
    rows = {}
    for name, value in gradient_estimators(counts, p, group).items():
        mean = float(probability @ value)
        sd = float(np.sqrt(probability @ (value - mean) ** 2))
        rows[name] = (mean, sd, float(empirical_probability @ value))
    return rows


def alert_precision(prevalence: float, recall: float, false_positive_rate: float) -> float:
    true_alerts = prevalence * recall
    alerts = true_alerts + (1 - prevalence) * false_positive_rate
    return true_alerts / alerts if alerts else float("nan")


def prevalence_demo(seed: int = 44, n: int = 200_000) -> dict[str, tuple[float, ...]]:
    """Use the same threshold with a new mixture, then move the negative score distribution."""
    rng = np.random.default_rng(seed)
    positive_uniform = rng.random(n)
    negative_uniform = rng.random(n)
    recall = 0.75
    rows = {}
    for label, prevalence, false_positive_rate in (
        ("Source mix", 0.20, 0.04),
        ("Lower prevalence only", 0.02, 0.04),
        ("Lower prevalence + harder negatives", 0.02, 0.09),
    ):
        positives = int(n * prevalence)
        detected = np.count_nonzero(recall - positive_uniform[:positives] > 0)
        false_alerts = np.count_nonzero(false_positive_rate - negative_uniform[: n - positives] > 0)
        rows[label] = (
            alert_precision(prevalence, recall, false_positive_rate),
            float(detected / (detected + false_alerts)),
            float(detected / positives),
            float(false_alerts / (n - positives)),
            float(1000 * false_alerts / n),
        )
    return rows


def transient_gains(
    transition: np.ndarray, updates: int, pulse: np.ndarray, readout: np.ndarray
) -> tuple[float, float, float, float]:
    """Return best axis gain, largest state gain, largest margin shift and signed pulse shift."""
    if updates < 0:
        raise ValueError("updates must be nonnegative")
    if not np.isclose(np.linalg.norm(pulse), 1.0):
        raise ValueError("Use a unit pulse for the gain comparison.")
    power = np.linalg.matrix_power(transition, updates)
    row = readout @ power
    return (
        float(np.linalg.norm(power, axis=0).max()),
        float(np.linalg.norm(power, ord=2)),
        float(np.linalg.norm(row)),
        float(row @ pulse),
    )


def transient_demo(
    lead: float = 1.04, pulse: tuple[float, float] | np.ndarray = (0.6, 0.8)
) -> dict[str, tuple[float, ...]]:
    """Compare two stable loops with the same eigenvalues and the same pass-one edit."""
    coupled = np.array([[0.8, 0.6], [0.0, 0.6]])
    diagonal = np.diag([0.8, 0.6])
    pulse = np.asarray(pulse, dtype=float)
    readout = np.array([1.0, 0.0])
    rows = {}
    for k in range(4):
        axis, state, margin, shift = transient_gains(coupled, k, pulse, readout)
        _, control, _, control_shift = transient_gains(diagonal, k, pulse, readout)
        rows[f"Pass {k + 1}"] = axis, state, margin, shift - lead, control, control_shift - lead
    return rows


def recurrent_margins(initial: np.ndarray, coupling: float) -> np.ndarray:
    """Return the visible margin at times zero, one and two for each initial state."""
    transition = np.array([[0.5, 1, 0], [0, 0.5, coupling], [0, 0, 0.5]])
    first = initial @ transition.T
    second = first @ transition.T
    return np.column_stack((initial[:, 0], first[:, 0], second[:, 0]))


def sensor_gap(initial_pair: np.ndarray, eta: float) -> float:
    """Return the separation of two scalar observations at the same sensor norm."""
    sensor = np.array([0, 1, eta])
    first, second = initial_pair @ (sensor / np.linalg.norm(sensor))
    return float(abs(first - second))


def temporal_demo() -> None:
    initial = np.array([[0.4, 0.4, 1], [0.4, 0.4, -1]])
    print("\ntemporal | visible margins at t=0 / 1 / 2")
    for coupling in (1, 0):
        for state, margins in zip(("+1", "−1"), recurrent_margins(initial, coupling), strict=True):
            print(
                f"coupling {coupling}, third coordinate {state}: "
                + " / ".join(f"{m:.2f}" for m in margins)
            )
    print("Extra sensor | gap between readings | distinguishable with error ±0.02")
    for eta in (0, 0.01, 1):
        gap = sensor_gap(initial, eta)
        print(f"eta={eta:g}: {gap:.6f} / {'yes' if gap > 0.04 else 'no'}")


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    scene_interval: tuple[float, float]
    row_interval: tuple[float, float]
    scene_normal_coverage: float
    row_normal_coverage: float


def bootstrap_demo(seed: int = 17, n: int = 96, copies: int = 8) -> BootstrapResult:
    """Compare resampling independent scenes against resampling their duplicated rows."""
    rng = np.random.default_rng(seed)
    effects = np.array([-1.0, 0.0, 1.0])
    probabilities = np.array([0.2, 0.45, 0.35])
    scenes = rng.choice(effects, n, p=probabilities)
    empirical = np.mean(scenes[:, None] == effects, axis=0)
    # Drawing counts is equivalent to drawing indices for this three-valued sample.
    scene_draws = rng.multinomial(n, empirical, size=3_000) @ effects / n
    rows = n * copies
    row_draws = rng.multinomial(rows, empirical, size=3_000) @ effects / rows
    scene_low, scene_high = np.quantile(scene_draws, [0.025, 0.975])
    row_low, row_high = np.quantile(row_draws, [0.025, 0.975])

    # The repeated experiment checks normal intervals separately from the percentile example.
    repeated = rng.multinomial(n, probabilities, size=6_000)
    means = repeated @ effects / n
    second_moment = repeated @ (effects**2) / n
    sd = np.sqrt(second_moment - means**2)
    deviation = abs(means - probabilities @ effects)
    return BootstrapResult(
        estimate=float(scenes.mean()),
        scene_interval=(float(scene_low), float(scene_high)),
        row_interval=(float(row_low), float(row_high)),
        scene_normal_coverage=float(np.mean(deviation <= 1.96 * sd / np.sqrt(n))),
        row_normal_coverage=float(np.mean(deviation <= 1.96 * sd / np.sqrt(n * copies))),
    )


def pca_geometry(reference: np.ndarray, changed: np.ndarray) -> tuple[float, float]:
    """Return the acute leading-axis angle in degrees and the top-two projector distance."""
    _, before = np.linalg.eigh(reference)
    _, after = np.linalg.eigh(changed)
    axis, changed_axis = before[:, -1], after[:, -1]
    overlap = axis @ changed_axis
    orthogonal = changed_axis - overlap * axis
    angle = np.degrees(np.arctan2(np.linalg.norm(orthogonal), abs(overlap)))
    first, second = before[:, -2:], after[:, -2:]
    projector_distance = np.linalg.norm(first @ first.T - second @ second.T, ord=2)
    return float(angle), float(projector_distance)


def eigengap_demo() -> dict[str, tuple[float, float, float]]:
    """Compare equal-norm perturbations inside and across a PCA plane."""
    close = np.diag([1.02, 1.0, 0.2])
    wide = np.diag([2.0, 1.0, 0.2])
    within = np.array([[0, 0.1, 0], [0.1, 0, 0], [0, 0, 0]])
    across = np.array([[0, 0, 0], [0, 0, 0.1], [0, 0.1, 0]])
    settings = {
        "Small leading gap": (close, within),
        "Large leading gap": (wide, within),
        "Perturb across the plane": (close, across),
    }
    return {
        label: (float(np.linalg.norm(delta, ord=2)), *pca_geometry(base, base + delta))
        for label, (base, delta) in settings.items()
    }


def transport_gains(tilt: int) -> np.ndarray:
    """Return each pairing's savings in units of 1/625, keeping ties exact."""
    if tilt not in (-1, 0, 1):
        raise ValueError("Choose tilt -1, 0 or 1.")
    change = 7 * int(tilt)
    return np.array([[611, 587 + change, 0], [541, 517 - change, 0], [0, 0, -625]]) - 500


def partial_matches(gain: np.ndarray) -> list[tuple[int, ...]]:
    """Each entry is a zero-based partner or -1. Enumerate all optimal integral plans."""
    if gain.shape != (3, 3) or not np.issubdtype(gain.dtype, np.integer):
        raise ValueError("Use a 3 by 3 matrix of integer gains.")
    scores = {}
    for plan in product(range(-1, 3), repeat=3):
        partners = [j for j in plan if j >= 0]
        if len(set(partners)) == len(partners):
            scores[plan] = sum(int(gain[i, j]) for i, j in enumerate(plan) if j >= 0)
    best = max(scores.values())
    return [plan for plan, score in scores.items() if score == best]


def deletion_check(plan: tuple[int, ...]) -> tuple[float, float, float]:
    """Mean firing Jaccard, deletion MAE and unmatched share of B's activity on four new rows."""
    used = [j for j in plan if j != -1]
    if len(plan) != 3 or len(set(used)) != len(used) or not set(used) <= {0, 1, 2}:
        raise ValueError("Use three slots, distinct real partners and -1 for each unmatched A.")
    codes = np.array([[2, 0, 0], [0, 2, 0], [1, 0, 0], [0, 0, 5]])
    shifts_a = -codes * np.array([0.96, 0.96, 1])
    shifts_b = -codes * np.array([0.96, 0.92, -1])
    if not used:
        return np.nan, np.nan, 1.0
    a, b = np.flatnonzero(np.array(plan) >= 0), used
    fired_a, fired_b = codes[:, a] > 0, codes[:, b] > 0
    overlap = (fired_a & fired_b).sum(axis=0) / (fired_a | fired_b).sum(axis=0)
    gap = np.abs(shifts_a[:, a] - shifts_b[:, b]).mean()
    unmatched = np.delete(codes, b, axis=1).sum() / codes.sum()
    return float(overlap.mean()), float(gap), float(unmatched)


def transport_demo() -> dict[str, tuple[float, ...]]:
    """Freeze the greedy and optimal assignments using only signed decoder geometry."""
    rows = {}
    for tilt in (-1, 0, 1):
        gain = transport_gains(tilt)
        optimal = partial_matches(gain)
        greedy = [-1] * 3
        for edge in np.argsort(-gain.ravel(), kind="stable"):
            i, j = divmod(int(edge), 3)
            if gain[i, j] >= 0 and greedy[i] == -1 and j not in greedy:
                greedy[i] = j
        for plan in dict.fromkeys([tuple(greedy), *optimal]):
            method = "optimal" if plan in optimal else "greedy"
            if plan == tuple(greedy) and plan in optimal:
                method = "greedy and optimal"
            partners = "".join(str(j + 1) if j >= 0 else "–" for j in plan)
            score = sum(int(gain[i, j]) for i, j in enumerate(plan) if j >= 0)
            rows[f"t={tilt}, {partners}, {method}"] = (float(score), *deletion_check(plan))
    return rows


def sketch_demo(distortion: float = 0.04) -> dict[str, tuple[float, ...]]:
    """Compare the original and mapped squared distances and a worst-case margin."""
    if not 0 <= distortion < 1:
        raise ValueError("distortion must be in [0, 1)")
    query = np.array([0, 0, 1])
    first = np.array([0.6, 0, 0.8])
    narrow = np.array([0, np.sqrt(1 - 0.795**2), 0.795])
    wide = np.array([0, 0.8, 0.6])
    scale = np.sqrt([1 + distortion, 1 - distortion, 1])
    results = {}
    for label, second in (("Narrow gap", narrow), ("Wide gap", wide)):
        offsets = np.stack((first, second)) - query
        original = np.square(offsets).sum(axis=1)
        mapped = np.square(offsets * scale).sum(axis=1)
        margin = (1 - distortion) * original[1] - (1 + distortion) * original[0]
        results[label] = tuple(float(value) for value in (*original, *mapped, margin))
    return results


def probe_responses(
    design: np.ndarray, probes: np.ndarray, penalty: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one ridge model per probe column. Return quadratic forms and training MSEs."""
    # Apply the label-to-score map without materializing its row-by-row Jacobian.
    gram = design.T @ design
    weights = np.linalg.solve(gram + penalty * np.eye(len(gram)), design.T @ probes)
    fitted = design @ weights
    return (probes * fitted).sum(axis=0), np.square(probes - fitted).mean(axis=0)


def trace_demo(seed: int = 13, draws: int = 16, views: int = 4) -> dict[str, tuple[float, ...]]:
    """Probe the W13 lookup term alone, keeping row order and test vectors paired."""
    families = 32
    if not 1 <= views <= families or draws < 1:
        raise ValueError("Use 1 to 32 views and at least one draw.")
    family, view = np.indices((families, views)).reshape(2, -1)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], (len(family), draws))
    repeated = rng.choice([-1.0, 1.0], (families, draws))[family]
    rows = {}
    for scale in (1, 5):
        gain = views * scale**2 / (views * scale**2 + 4)
        for label, ids in (("Aligned", family), ("Cyclic", (family + view) % families)):
            design = scale * np.eye(families)[ids]
            iid, _ = probe_responses(design, signs, penalty=4)
            grouped, mse = probe_responses(design, repeated, penalty=4)
            rows[f"{label}, scale {scale}"] = (
                families * gain,
                float(iid.mean()),
                float(grouped.mean()),
                float(mse.mean()),
            )
    return rows


def tilted_dictionary(tilt: float) -> np.ndarray:
    """Five unit decoder columns in four dimensions, with a tunable fourth component."""
    if not 0 <= tilt < 1:
        raise ValueError("Use a tilt in [0, 1).")
    s = np.sqrt((1 - tilt**2) / 3)
    return np.array(
        [
            [s, s, s, s, 0],
            [s, -s, -s, s, 0],
            [s, -s, s, -s, 0],
            [tilt, tilt, -tilt, -tilt, 1],
        ]
    )


def rival_pair_gap(decoder: np.ndarray, active: tuple[int, int]) -> float:
    """Distance from the sum of two atoms to the closest other two-column span."""
    chosen = tuple(sorted(active))
    if decoder.shape[1] < 3 or not 0 <= chosen[0] < chosen[1] < decoder.shape[1]:
        raise ValueError("Choose two distinct indices from a dictionary of at least three atoms.")
    target = decoder[:, chosen].sum(axis=1)
    residuals = []
    for pair in combinations(range(decoder.shape[1]), 2):
        if pair == chosen:
            continue
        rival = decoder[:, pair]
        coefficients = np.linalg.lstsq(rival, target, rcond=None)[0]
        residuals.append(np.linalg.norm(target - rival @ coefficients))
    return float(min(residuals))


def sparse_demo() -> dict[str, tuple[float, ...]]:
    """Check a sufficient uniqueness condition and a specific support by enumeration."""
    rows = {}
    for tilt in (0, 0.25, 0.5):
        decoder = tilted_dictionary(tilt)
        gram = decoder.T @ decoder
        np.fill_diagonal(gram, 0)
        coherence = float(np.abs(gram).max())
        swap = decoder @ np.array([1, 1, -1, -1, 0])
        rows[f"Tilt {tilt:g}"] = (
            coherence,
            1 - 3 * coherence,
            float(np.linalg.norm(swap)),
            rival_pair_gap(decoder, (0, 1)),
        )
    return rows


def audit_rejections(rate: float, scenes: int = 100, copies: int = 4) -> np.ndarray:
    """Exact first-crossing probabilities for four audits of independent negative scenes.

    Return the final binomial test, repeated binomial test, likelihood ratio and copy control.
    The control incorrectly treats each observation as 'copies' independent ones. All four
    rules inspect data at scene boundaries with the same maximum number of unique scenes.
    """
    if not 0 <= rate <= 1 or scenes < 1 or copies < 1:
        raise ValueError("Use a probability and positive scene and copy counts.")
    null, alternative, level = 0.04, 0.12, 0.05
    null_mass = np.ones(1)
    alive = np.ones((4, 1))
    rejected = np.zeros(4)
    for n in range(1, scenes + 1):
        # Compute the null tail on all paths. Only surviving paths can newly reject.
        null_mass = np.convolve(null_mass, [1 - null, null])
        small_tail = np.cumsum(null_mass[::-1])[::-1] <= level
        k = np.arange(n + 1)
        log_lr = k * np.log(alternative / null) + (n - k) * np.log((1 - alternative) / (1 - null))
        stop = np.stack(
            (
                small_tail & (n == scenes),
                small_tail,
                log_lr >= -np.log(level),
                copies * log_lr >= -np.log(level),
            )
        )
        next_mass = np.zeros((4, n + 1))
        next_mass[:, :-1] += (1 - rate) * alive
        next_mass[:, 1:] += rate * alive
        rejected += (next_mass * stop).sum(axis=1)
        next_mass[stop] = 0
        alive = next_mass
    return rejected


def sequential_demo() -> dict[str, tuple[float, ...]]:
    """Compare audit size at the null with power against two harder negative streams."""
    return {
        f"False-positive rate {rate:.0%}": tuple(float(p) for p in audit_rejections(rate))
        for rate in (0.04, 0.09, 0.12)
    }


def main() -> None:
    slope_columns = "cost gap / output 2 via 1 / via 2 / value error² / J error²"
    extensions = {
        "ridge": (trace_demo, "exact trace / row signs / family signs / family-label MSE"),
        "ring": (
            math_geometry.ring_stress_demo,
            "one / two / graph / shuffled / input PCA / two last arc / graph last arc",
        ),
        "slopes": (math_geometry.penalty_demo, slope_columns),
        "eigengap": (
            sparse_demo,
            "coherence / lower bound / fixed swap distance / best rival distance",
        ),
        "prevalence": (
            sequential_demo,
            "rejection probability by scene 100 | final / repeated / likelihood ratio / copied",
        ),
    }
    choices = ", ".join(extensions)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "workshop",
        choices=(
            "ridge",
            "ring",
            "edits",
            "slopes",
            "causal",
            "retention",
            "overlap",
            "gradient",
            "transient",
            "temporal",
            "prevalence",
            "bootstrap",
            "eigengap",
            "transport",
            "sketch",
            "all",
        ),
        nargs="?",
        default="all",
    )
    parser.add_argument(
        "--extension",
        action="store_true",
        help=f"run the graduate comparison for {choices} or all",
    )
    args = parser.parse_args()
    workshop = args.workshop
    numerical_workshops = {
        "ridge": (ridge_demo, "clean MSE / noisy MSE"),
        "ring": (
            math_geometry.ring_demo,
            "neighbor recall | all 120 / last arc of 5 / at 358.5 degrees",
        ),
        "edits": (edit_demo, "target shift / protected shift / weighted squared cost"),
        "slopes": (math_geometry.slopes_demo, slope_columns),
        "causal": (causal_demo, "score contrasts"),
        "retention": (retention_demo, "lower / upper (counts except the cap fraction)"),
        "gradient": (gradient_demo, "exact mean / exact SD / sampled mean"),
        "transient": (
            transient_demo,
            "best axis / state gain / max shift / margin / diagonal gain / diagonal margin",
        ),
        "eigengap": (
            eigengap_demo,
            "perturbation norm / axis angle (degrees) / projector distance",
        ),
        "transport": (
            transport_demo,
            "gain / firing Jaccard / deletion MAE / unmatched B mass",
        ),
        "sketch": (
            sketch_demo,
            "original squared distances A / B / mapped squared distances A / B / certificate margin",
        ),
        "prevalence": (
            prevalence_demo,
            "expected precision / simulated precision / recall / FPR / false alerts per 1,000",
        ),
    }
    if args.extension:
        numerical_workshops = extensions
        if workshop != "all" and workshop not in numerical_workshops:
            parser.error(f"--extension is available for {choices} or all")
    for name, (run, columns) in numerical_workshops.items():
        if workshop in (name, "all"):
            print(f"\n{name} | {columns}")
            for label, values in run().items():
                row = values if isinstance(values, tuple) else (values,)
                print(f"{label:38s}  " + " / ".join(f"{value:.5f}" for value in row))
    if args.extension:
        return
    if workshop in ("overlap", "all"):
        print()
        overlap.report()
    if workshop in ("temporal", "all"):
        temporal_demo()
    if workshop in ("bootstrap", "all"):
        result = bootstrap_demo()
        print("\nbootstrap | copied rows, original scene estimand")
        print(f"Estimate: {result.estimate:.5f}")
        print(
            f"Scene percentile interval: {result.scene_interval[0]:.5f} to {result.scene_interval[1]:.5f}"
        )
        print(
            f"Row percentile interval: {result.row_interval[0]:.5f} to {result.row_interval[1]:.5f}"
        )
        print(
            f"Scene/row normal interval coverage: {result.scene_normal_coverage:.2%} / {result.row_normal_coverage:.2%}"
        )


if __name__ == "__main__":
    main()
