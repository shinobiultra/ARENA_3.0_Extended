"""Small checks for the optional whiteboard workshops in guides/math_studio.md."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import combinations, product
from math import comb

import numpy as np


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
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "workshop",
        choices=(
            "ridge",
            "edits",
            "causal",
            "gradient",
            "temporal",
            "prevalence",
            "bootstrap",
            "eigengap",
            "sketch",
            "all",
        ),
        nargs="?",
        default="all",
    )
    parser.add_argument(
        "--extension",
        action="store_true",
        help="run the graduate comparison for ridge, eigengap, prevalence or all",
    )
    args = parser.parse_args()
    workshop = args.workshop
    numerical_workshops = {
        "ridge": (ridge_demo, "clean MSE / noisy MSE"),
        "edits": (edit_demo, "target shift / protected shift / weighted squared cost"),
        "causal": (causal_demo, "score contrasts"),
        "gradient": (gradient_demo, "exact mean / exact SD / sampled mean"),
        "eigengap": (
            eigengap_demo,
            "perturbation norm / axis angle (degrees) / projector distance",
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
        numerical_workshops = {
            "ridge": (trace_demo, "exact trace / row signs / family signs / family-label MSE"),
            "eigengap": (
                sparse_demo,
                "coherence / lower bound / fixed swap distance / best rival distance",
            ),
            "prevalence": (
                sequential_demo,
                "rejection probability by scene 100 | final / repeated / likelihood ratio / copied",
            ),
        }
        if workshop != "all" and workshop not in numerical_workshops:
            parser.error("--extension is available for ridge, eigengap, prevalence or all")
    for name, (run, columns) in numerical_workshops.items():
        if workshop in (name, "all"):
            print(f"\n{name} | {columns}")
            for label, values in run().items():
                row = values if isinstance(values, tuple) else (values,)
                print(f"{label:38s}  " + " / ".join(f"{value:.5f}" for value in row))
    if args.extension:
        return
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
