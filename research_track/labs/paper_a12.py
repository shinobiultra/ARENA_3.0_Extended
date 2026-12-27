"""When does a two-dimensional autoencoder prefer examples to coordinate axes?"""

import json
from argparse import ArgumentParser
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from math import cos, pi, sqrt

import numpy as np

N = 160
M = 2
STEPS = 50_000
WARMUP = 2_500
SIZES = (4, 8, 16, 32, 64, 128, 256, 512)
SEEDS = (3, 11, 29, 47)
BANKS = 64
PANEL_SIZE = 8_192


@dataclass(frozen=True)
class Result:
    seed: int
    size: int
    train: float
    test: float
    axis: float
    axis_null: float
    example: float
    example_null: float
    fixed_null: float
    d_axis: float
    d_example: float
    overlap: int

    @property
    def axis_excess(self) -> float:
        return self.axis - self.axis_null

    @property
    def example_excess(self) -> float:
        return self.example - self.example_null


def examples(rng: np.random.Generator, count: int) -> np.ndarray:
    """Draw independent unit-length rows, rejecting empty draws."""
    x = np.empty((count, N))
    pending = np.arange(count)
    while pending.size:
        active = rng.random((pending.size, N)) < 1 / 16
        rows = active * rng.random(active.shape)
        norms = np.linalg.norm(rows, axis=1)
        keep = norms > 0
        x[pending[keep]] = rows[keep] / norms[keep, None]
        pending = pending[~keep]
    if not np.allclose((x * x).sum(axis=1), 1.0, atol=1e-10, rtol=0):
        raise ValueError("Invalid unit-length data")
    return x


def inputs(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One nested stream, shared initial weights and two sets of control banks."""
    train = examples(np.random.default_rng([seed, 0]), SIZES[-1])
    bound = sqrt(6 / (N + M))
    w0 = np.random.default_rng([seed, 1]).uniform(-bound, bound, (M, N))
    fresh = examples(np.random.default_rng([seed, 2]), BANKS * SIZES[-1])
    rotations = np.random.default_rng([seed, 3]).normal(size=(BANKS, N, N))
    bases, _ = np.linalg.qr(rotations)
    # Columns of Gaussian QR are random orthogonal directions up to sign.
    return train, w0, fresh.reshape(BANKS, SIZES[-1], N), bases.transpose(0, 2, 1)


def risk(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> float:
    prediction = np.maximum((x @ w.T) @ w + b, 0)
    return float(np.mean(np.sum((prediction - x) ** 2, axis=1)))


def gradient(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Full-batch derivatives, packed into rows for both weights and bias."""
    h = x @ w.T
    z = h @ w + b
    residual = (z - x) * (z > 0)
    grad = np.empty((len(w) + 1, x.shape[1]))
    grad[:-1] = h.T @ residual + (residual @ w.T).T @ x
    grad[-1] = residual.sum(axis=0)
    grad *= 2 / len(x)
    return grad


def rate(step: int) -> float:
    """One-based step, ending at zero."""
    if step <= WARMUP:
        return 0.001 * step / WARMUP
    return 0.0005 * (1 + cos(pi * (step - WARMUP) / (STEPS - WARMUP)))


def fit(x: np.ndarray, w0: np.ndarray, steps: int = STEPS) -> tuple[np.ndarray, np.ndarray]:
    """Restart from w0 and zero output biases. AdamW shares no state across fits."""
    theta = np.vstack((w0, np.zeros(w0.shape[1])))
    first = np.zeros_like(theta)
    second = np.zeros_like(theta)
    for t in range(1, steps + 1):
        g = gradient(x, theta[:-1], theta[-1])
        first *= 0.9
        first += 0.1 * g
        second *= 0.999
        second += 0.001 * g * g
        lr = rate(t)
        theta *= 1 - lr * 0.01
        theta -= (lr / (1 - 0.9**t)) * first / (np.sqrt(second / (1 - 0.999**t)) + 1e-8)
    if not np.isfinite(theta).all():
        raise FloatingPointError("Nonfinite parameters")
    return theta[:-1], theta[-1]


def plane(w: np.ndarray) -> np.ndarray:
    """Rows are orthonormal directions spanning the encoder's row space."""
    if np.linalg.matrix_rank(w) != w.shape[0]:
        raise ValueError("Encoder has lost rank")
    return np.linalg.svd(w, full_matrices=False)[2]


def alignment(q: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Squared projection lengths for unit rows of shape (..., candidates, inputs)."""
    return ((rows @ q.T) ** 2).sum(axis=-1)


def peaks(observed: np.ndarray, controls: np.ndarray) -> tuple[float, float]:
    """Largest observed score and mean of maxima over equally large null banks."""
    if observed.ndim != 1 or controls.ndim != 2 or controls.shape[1] != observed.size:
        raise ValueError("Expected matched candidate counts")
    return float(observed.max()), float(controls.max(axis=1).mean())


def dimensions(h: np.ndarray) -> np.ndarray:
    """Paper's fractional dimensions with one hidden vector per row."""
    numerator = (h * h).sum(axis=1) ** 2
    # h_i (H^T H) h_i^T avoids a quadratic allocation of all pairwise overlaps.
    denominator = ((h @ (h.T @ h)) * h).sum(axis=1)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


Score = Callable[[np.ndarray, np.ndarray], np.ndarray]
Pool = Callable[[np.ndarray, np.ndarray], tuple[float, float]]


def study(score: Score = alignment, pool: Pool = peaks) -> Iterator[Result]:
    """Yield every final fit in the predetermined order. No model selection."""
    panel = examples(np.random.default_rng([20261227, 4]), PANEL_SIZE)
    if abs(risk(panel, np.zeros((M, N)), np.zeros(N)) - 1) > 1e-10:
        raise ValueError("Unexpected zero-predictor risk")
    panel_rows = {row.tobytes() for row in panel}
    axes = np.eye(N)
    for seed in SEEDS:
        train, w0, fresh, bases = inputs(seed)
        fixed = score(plane(w0), fresh)
        for size in SIZES:
            x = train[:size]
            w, b = fit(x, w0)
            q = plane(w)
            axis, axis_null = pool(score(q, axes), score(q, bases))
            example, example_null = pool(score(q, x), score(q, fresh[:, :size]))
            row = Result(
                seed,
                size,
                risk(x, w, b),
                risk(panel, w, b),
                axis,
                axis_null,
                example,
                example_null,
                float(fixed[:, :size].max(axis=1).mean()),
                float(dimensions(w.T).max()),
                float(dimensions(x @ w.T).max()),
                sum(item.tobytes() in panel_rows for item in x),
            )
            if not np.isfinite(list(asdict(row).values())).all():
                raise FloatingPointError(f"Nonfinite result at {seed=}, {size=}")
            yield row


FIELDS = (
    "train",
    "test",
    "axis",
    "axis_null",
    "axis_excess",
    "example",
    "example_null",
    "example_excess",
    "fixed_null",
    "d_axis",
    "d_example",
)


def summary(rows: list[Result]) -> str:
    if [(r.seed, r.size) for r in rows] != [(s, t) for s in SEEDS for t in SIZES]:
        raise ValueError("Missing or out-of-order fits")
    lines = ["   T " + " ".join(f"{key:>14}" for key in FIELDS)]
    for size in SIZES:
        group = [r for r in rows if r.size == size]
        means = [np.mean([getattr(r, key) for r in group]) for key in FIELDS]
        lines.append(f"{size:4d} " + " ".join(f"{v:14.6f}" for v in means))
    return "\n".join(lines)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", action="store_true", help="Print all fits as they finish")
    args = parser.parse_args()
    rows = []
    for row in study():
        rows.append(row)
        if args.jsonl:
            print(json.dumps(asdict(row), allow_nan=False), flush=True)
    table = summary(rows)
    if not args.jsonl:
        print(table)


if __name__ == "__main__":
    main()
