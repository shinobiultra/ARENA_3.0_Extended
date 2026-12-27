"""Small NumPy experiments for the ring and repeated-point workshops."""

from collections.abc import Callable

import numpy as np

Pool = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
Fit = Callable[
    [np.ndarray, np.ndarray, np.ndarray, float, float], tuple[np.ndarray, np.ndarray, float]
]

BANK = np.arange(0, 360, 15)
QUERY = np.arange(1.5, 360, 3)


def ring_data(seed: int, nuisance: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair the angle, distractor and measurement draws across nuisance scales."""
    if nuisance < 0:
        raise ValueError("Use a nonnegative distractor scale.")
    rng = np.random.default_rng(seed)
    train = rng.uniform(0, 360, 1024)

    def sample(degrees: np.ndarray) -> np.ndarray:
        t = np.deg2rad(degrees)
        noise = rng.normal(size=(len(t), 2))
        x = np.column_stack((np.cos(t), np.sin(t), nuisance * noise))
        return x + rng.normal(scale=0.03, size=x.shape)

    return sample(train), sample(BANK), sample(QUERY)


def squared_distances(rows: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return np.square(rows[:, None] - centers[None, :]).sum(axis=-1)


def ring_centers(train: np.ndarray) -> np.ndarray:
    """Initialize 12 centers farthest-first, then run 20 Lloyd updates."""
    centers = train[:1].copy()
    while len(centers) < 12:
        index = squared_distances(train, centers).min(axis=1).argmax()
        centers = np.vstack((centers, train[index]))
    for _ in range(20):
        nearest = squared_distances(train, centers).argmin(axis=1)
        if np.unique(nearest).size != len(centers):
            raise ValueError("A center went unused during fitting.")
        centers = np.stack([train[nearest == i].mean(axis=0) for i in range(len(centers))])
    return centers


def ring_codes(rows: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Weight just the nearest two centers. Break exact distance ties by atom index."""
    d = squared_distances(rows, centers)
    top = np.argsort(d, axis=1, kind="stable")[:, :2]
    selected = np.take_along_axis(d, top, axis=1)
    weights = np.exp(-(selected - selected[:, :1]) / 0.10)
    if np.any(weights == 0):
        raise ValueError("Underflow changed the number of active coefficients.")
    codes = np.zeros_like(d, dtype=float)
    np.put_along_axis(codes, top, weights / weights.sum(axis=1, keepdims=True), axis=1)
    return codes


def graph_plane(train_z: np.ndarray) -> np.ndarray:
    """Count joint firings on TRAIN and take two nonconstant Laplacian eigenvectors."""
    if train_z.ndim != 2 or train_z.shape[1] < 4:
        raise ValueError("Use a code matrix with at least four atoms.")
    active = (train_z > 0).astype(float)
    adjacency = active.T @ active
    np.fill_diagonal(adjacency, 0)
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    values, vectors = np.linalg.eigh(laplacian)
    if values[1] < 1e-9 or values[3] - values[2] < 1e-9:
        raise ValueError("The graph is disconnected or the two-dimensional plane is ambiguous.")
    return vectors[:, 1:3]


def pool_codes(
    train_z: np.ndarray, z: np.ndarray, permutation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Use one fitted map for the bank and queries, then reassign its atom coordinates."""
    u = graph_plane(train_z)
    return z @ u, z @ u[permutation]


def ring_readouts(
    pool: Pool = pool_codes, seed: int = 15, nuisance: float = 0.20
) -> dict[str, np.ndarray]:
    """Fit on unlabeled TRAIN only. Each result stacks bank rows above DEV queries."""
    train, bank, query = ring_data(seed, nuisance)
    centers = ring_centers(train)
    rows = np.vstack((bank, query))
    z = ring_codes(rows, centers)
    permutation = np.random.default_rng(seed + 100).permutation(len(centers))
    graph, shuffled = pool(ring_codes(train, centers), z, permutation)
    mean = train.mean(axis=0)
    _, _, vt = np.linalg.svd(train - mean, full_matrices=False)
    return {
        "One atom": np.eye(len(centers))[z.argmax(axis=1)],
        "Two atoms": z,
        "Graph": graph,
        "Shuffled": shuffled,
        "Input PCA": (rows - mean) @ vt[:2].T,
    }


def ring_credit(coords: np.ndarray) -> np.ndarray:
    """Score the bracketing pair, splitting any unfilled slots uniformly at a tie."""
    correct = np.abs((QUERY[:, None] - BANK + 180) % 360 - 180) < 15
    d = squared_distances(coords[len(BANK) :], coords[: len(BANK)])
    cutoff = np.partition(d, 1, axis=1)[:, 1:2]
    tied = np.abs(d - cutoff) <= 1e-12
    closer = (d < cutoff) & ~tied
    remaining = 2 - closer.sum(axis=1, keepdims=True)
    credit = closer + tied * remaining / tied.sum(axis=1, keepdims=True)
    return (correct * credit).sum(axis=1) / 2


def ring_demo(
    pool: Pool = pool_codes, seed: int = 15, nuisance: float = 0.20
) -> dict[str, tuple[float, float, float]]:
    """Compare mean recall over the turn, on the last arc and at 358.5 degrees."""
    results = {}
    for name, coords in ring_readouts(pool, seed, nuisance).items():
        credit = ring_credit(coords)
        results[name] = (float(credit.mean()), float(credit[QUERY > 345].mean()), float(credit[-1]))
    return results


def ring_stress_demo(pool: Pool = pool_codes) -> dict[str, tuple[float, ...]]:
    """Refit at both scales with the same draws in each pair of runs."""
    rows = {}
    for scale in (0.20, 0.85):
        for seed in (15, 16, 17):
            scores = ring_demo(pool, seed, scale)
            full = tuple(row[0] for row in scores.values())
            rows[f"{scale:.2f}, seed {seed}"] = (*full, scores["Two atoms"][1], scores["Graph"][1])
    return rows


def slope_inputs(copies: int) -> np.ndarray:
    """Add copies of the designated point to the same seven ordinary rows."""
    if copies < 0:
        raise ValueError("Use a nonnegative number of copies.")
    eye = np.eye(3)
    return np.vstack((eye, -eye, eye[:1] / 2, np.ones((copies, 3))))


def gate_bank(shared: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return seven fixed input weight rows and their pre-activation offsets."""
    eye = np.eye(3)
    if shared:
        positive = 1.25 * eye - 0.25 * np.ones_like(eye)
        return np.vstack((positive, -eye, np.ones(3))), np.array([-5 / 8] * 3 + [0] * 3 + [-2])
    return np.vstack((eye, -eye, np.zeros(3))), np.array([0] * 6 + [-1])


def fit_bank(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, cost: float, eta: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Jointly fit values and slopes. Return decoder, Jacobian at p and summed cost."""
    if cost < 0 or eta < 0:
        raise ValueError("Use nonnegative gate and derivative penalties.")
    z = np.maximum(x @ w.T + b, 0)
    target = np.abs(x)
    g = w * (w @ np.ones(3) + b > 0)[:, None]
    design = np.vstack((z, np.sqrt(eta) * g.T))
    labels = np.vstack((target, np.sqrt(eta) * np.eye(3)))
    decoder = np.linalg.lstsq(design, labels, rcond=None)[0]
    jacobian = decoder.T @ g
    loss = np.square(z @ decoder - target).sum() + cost * np.count_nonzero(z)
    return decoder, jacobian, float(loss + eta * np.square(jacobian - np.eye(3)).sum())


def slope_case(
    copies: int, cost: float = 1 / 16, eta: float = 0.0, fit: Fit = fit_bank
) -> tuple[str, tuple[float, ...]]:
    """Select the cheaper bank, then compare output 2 after two equal-sized nudges."""
    x = slope_inputs(copies)
    coordinate = fit(x, *gate_bank(False), cost, eta)
    shared = fit(x, *gate_bank(True), cost, eta)
    gap = shared[2] - coordinate[2]
    use_shared = gap < -1e-12
    decoder, jacobian, _ = shared if use_shared else coordinate
    w, b = gate_bank(use_shared)
    p = np.ones(3)

    def predict(row: np.ndarray) -> np.ndarray:
        return np.maximum(row @ w.T + b, 0) @ decoder

    value = predict(p)
    via_first = predict(p + np.eye(3)[0] / 16)
    via_second = predict(p + np.eye(3)[1] / 16)
    name = "shared" if use_shared else "coordinate"
    return name, (
        float(gap),
        float(via_first[1]),
        float(via_second[1]),
        float(np.square(value - p).sum()),
        float(np.square(jacobian - np.eye(3)).sum()),
    )


def slopes_demo(fit: Fit = fit_bank) -> dict[str, tuple[float, ...]]:
    """Change the number of copies. Remove the activation charge at two copies."""
    rows = {}
    for copies, cost in ((0, 1 / 16), (1, 1 / 16), (2, 1 / 16), (2, 0)):
        name, values = slope_case(copies, cost, fit=fit)
        control = "" if cost else ", free gates"
        rows[f"m={copies}{control}, {name}"] = values
    return rows


def penalty_demo(fit: Fit = fit_bank) -> dict[str, tuple[float, ...]]:
    """Charge the slope term once at p, regardless of how often p appears."""
    rows = {}
    for copies in (2, 5):
        name, values = slope_case(copies, eta=1 / 16, fit=fit)
        rows[f"m={copies}, {name}"] = values
    return rows
