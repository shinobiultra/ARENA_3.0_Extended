"""Exploratory synthetic probe experiment. Run with Python 3.10+ and NumPy.

Two binary targets are deterministic signs of orthogonal Gaussian coordinates
in the same 1,024-D representation. Each is perfectly separable before projection.
Only their variances differ. There is no per-feature standardization or whitening.
This is a constructed counterexample, not an estimate for a real model.

Each run draws a fresh unlabeled training pool for PCA, a disjoint labeled
training set, and an independent test set. All probes share the same rows,
folds, tuning grid and label permutation. Four-fold tuning spends no extra labels.
"""

import argparse
import os

# Small dense factorizations are usually faster without a large thread pool.
for env in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(env, "1")

import numpy as np

DIM = 1024
RANKS = (32, 512)
N_UNLABELED, N_LABELED, N_TEST = 4096, 256, 2048
VARIANCES = np.array([0.55, 3.5])  # remaining 1,022 directions have unit variance
PENALTIES = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
FOLDS = 4


def balanced_accuracy(scores, labels):
    """Mean of the two per-class recalls, with samples on axis zero."""
    positive = labels > 0
    predicted = scores > 0
    return 0.5 * (
        (predicted & positive).sum(0) / positive.sum(0)
        + (~predicted & ~positive).sum(0) / (~positive).sum(0)
    )


def predict(x, y, holdout):
    """Dual ridge path with fitted intercept and trace-scaled regularization."""
    mean = x.mean(axis=0)
    xc = x - mean
    kernel = xc @ xc.T
    eig, vec = np.linalg.eigh(kernel)
    scale = np.trace(kernel) / len(x)
    factors = 1.0 / (np.maximum(eig, 0)[:, None] + scale * PENALTIES)
    # Shape (samples, targets, penalties). Reuse the factorization across targets.
    baseline = y.mean(axis=0)
    rhs = vec.T @ (y - baseline)
    weights = (rhs[:, :, None] * factors[:, None, :]).reshape(len(x), -1)
    scores = ((holdout - mean) @ xc.T) @ (vec @ weights)
    return scores.reshape(len(holdout), y.shape[1], -1) + baseline[None, :, None]


def evaluate(features, labels, test_labels):
    """Select a separate penalty for each target without using test scores."""
    x = features[:N_LABELED]
    folds = np.arange(len(x)) % FOLDS
    oof = np.empty((*labels.shape, len(PENALTIES)))
    for f in range(FOLDS):
        train = folds != f
        oof[~train] = predict(x[train], labels[train], x[~train])
    best = balanced_accuracy(oof, labels[:, :, None]).argmax(axis=1)
    path = predict(x, labels, features[N_LABELED:])
    scores = path[:, np.arange(labels.shape[1]), best]
    return balanced_accuracy(scores, test_labels)


def experiment(seed):
    rng = np.random.default_rng(seed)
    axes = np.linalg.qr(rng.standard_normal((DIM, 2)))[0]
    x = rng.standard_normal((N_UNLABELED + N_LABELED + N_TEST, DIM))
    z = x @ axes
    x += (z * (np.sqrt(VARIANCES) - 1)) @ axes.T
    pool, examples = x[:N_UNLABELED], x[N_UNLABELED:]
    y = np.where(z[N_UNLABELED:] >= 0, 1.0, -1.0)
    assert np.array_equal(np.sign(examples @ axes), y)
    train, test = y[:N_LABELED], y[N_LABELED:]
    labels = np.column_stack((train, train[rng.permutation(len(train))]))
    test_labels = np.column_stack((test, test))

    centered = pool - pool.mean(axis=0)
    pc = np.linalg.eigh(centered.T @ centered)[1][:, ::-1]
    random_basis = np.linalg.qr(rng.standard_normal((DIM, max(RANKS))))[0]
    result = {"Raw": np.r_[evaluate(examples, labels, test_labels), 1.0, 1.0]}
    for name, basis in (("PCA", pc), ("Random", random_basis)):
        for k in RANKS:
            projection = basis[:, :k]
            energy = ((projection.T @ axes) ** 2).sum(axis=0)
            acc = evaluate(examples @ projection, labels, test_labels)
            result[f"{name}-{k}"] = np.r_[acc, energy]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8, help="run seeds 0 through N-1")
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("--seeds must be at least 2 for sample standard deviations")
    runs = [experiment(seed) for seed in range(args.seeds)]
    print(
        f"{DIM} dimensions, {N_UNLABELED} unlabeled train, {N_LABELED} labeled train,"
        f" {N_TEST} test, {args.seeds} seeds. Target variances {VARIANCES.tolist()}."
    )
    print("Test balanced accuracy (%) as mean +/- seed SD. Null uses shuffled training labels.")
    print("Axis (%) is mean squared projected length of each planted unit direction.")
    print("Method       Quiet          Loud           Null Q   Null L   Axis Q   Axis L")
    for name in runs[0]:
        rows = np.array([run[name] for run in runs]) * 100
        assert np.isfinite(rows).all() and rows.min() >= 0 and rows.max() <= 100 + 1e-8
        m, s = rows.mean(axis=0), rows.std(axis=0, ddof=1)
        print(
            f"{name:<12} {m[0]:4.1f} +/- {s[0]:3.1f}   {m[1]:4.1f} +/- {s[1]:3.1f}"
            + "".join(f"{v:9.1f}" for v in m[2:])
        )


if __name__ == "__main__":
    main()
