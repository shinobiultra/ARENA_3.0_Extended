"""Exploratory paired group resampling of two released Verbalizers evaluations.

See Crossed.md for sampling assumptions and provenance. grid.npz is a modified
numeric extract of the Apache-2.0 data release, copyright 2026 Anthropic PBC.
Only zero-based column offsets into the two course tables are stored there.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SHAPES = {"taboo": (20, 100), "steer": (57, 48)}
# SHA-256 of C-order little-endian int32 grid offsets. Validate the numbers,
# independently of the ZIP container's metadata.
DIGEST = {
    "taboo": "4134e4ddac9249731bd0736a20283f0aa84f1039ffd9b893885a694b1b8e5d1e",
    "steer": "dfe02fcf969eb34dbbcd75882dbb08ebcee59c602184cb158f1c361c82539fa4",
}
DRAWS, SEED = 10_000, 20261229


def verify_grid(lane, grid):
    if grid.shape != SHAPES[lane] or grid.dtype.kind not in "iu":
        raise ValueError(f"{lane} needs an integer grid of shape {SHAPES[lane]}")
    if not np.array_equal(np.sort(grid.ravel()), np.arange(grid.size)):
        raise ValueError("Grid must use each original item once")
    payload = np.ascontiguousarray(grid, dtype="<i4").tobytes()
    if hashlib.sha256(payload).hexdigest() != DIGEST[lane]:
        raise ValueError("Alignment changed despite a valid permutation")


def align(keys):
    """Sort both axes lexicographically. Require a complete unique Cartesian grid."""
    pairs = [tuple(key.split("|")) for key in keys]
    if not pairs or any(len(pair) != 2 or not all(pair) for pair in pairs):
        raise ValueError("Malformed two-axis key")
    rows, cols = (sorted(set(axis)) for axis in zip(*pairs))
    offsets = {key: k for k, key in enumerate(pairs)}
    if len(offsets) != len(pairs) or len(pairs) != len(rows)*len(cols):
        raise ValueError("Missing or repeated cell")
    return np.array([[offsets[i, j] for j in cols] for i in rows], dtype="<i4")


def archive(lane):
    with np.load(HERE / "data" / f"{lane}.npz", allow_pickle=False) as src:
        return dict(src)


def source_grid(root, lane):
    """Check original release JSON against all corresponding course cells."""
    rel = f"work/evals/trajectories/peritem/{lane}.json"
    expected = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))[rel]
    raw = (root / rel).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unrecognized release file {rel}")
    table = json.loads(raw)
    grid = align(table["item_ids"])
    verify_grid(lane, grid)
    data = archive(lane)
    if table["lane"] != lane or set(table["cells"]) != set(data["names"]):
        raise ValueError("Evaluation or checkpoint selection changed")
    x = np.asarray([table["cells"][name] for name in data["names"]], dtype=float)
    if lane == "steer":
        labels = [key.split("|")[0] for key in table["item_ids"]]
        if labels != table["item_labels"]:
            raise ValueError("Concept and group labels disagree")
        np.testing.assert_array_equal(np.unique(labels, return_inverse=True)[1], data["labels"])
        np.testing.assert_array_equal(x[:, :, 1], data["reads"])
        x = x[:, :, 0] / x[:, :, 1]  # alpha = 1 only
    np.testing.assert_array_equal(x, data["X"])
    return grid


def endpoints(lane, grid):
    """Return axes [step 100 or 500, run, row group, column group]."""
    verify_grid(lane, grid)
    data = archive(lane)
    times = list(data["times"])
    ids = data["indices"][[times.index(100), times.index(500)]]
    wanted = np.array([[f"{r}_{t}" for r in data["runs"]] for t in (100, 500)])
    np.testing.assert_array_equal(data["names"][ids], wanted)
    z = data["X"][ids][:, :, grid]
    if z.shape != (2, 12, *SHAPES[lane]):
        raise ValueError("Unexpected endpoint shape")
    if lane == "steer":
        if not np.isfinite(z).all():
            raise ValueError("Steering requires complete concept × carrier coverage")
        np.testing.assert_array_equal(data["labels"][grid], np.broadcast_to(np.arange(57)[:, None], grid.shape))
    elif not np.isin(z[~np.isnan(z)], [0., 1.]).all():
        raise ValueError("Taboo outcomes must be binary or missing")
    return z, data["change_point"][-1], data["change_interval"][-1]


def contrast(z, rows, cols):
    """One paired mean change per draw. Skip missing entries inside each run."""
    if z.ndim != 4 or z.shape[0] != 2:
        raise ValueError("Expected two steps and axes [run, row, column]")
    _, runs, g, h = z.shape
    if (rows.ndim != 2 or rows.shape[1] != g or cols.shape != (len(rows), h)
            or (rows < 0).any() or (cols < 0).any()):
        raise ValueError("Check draw multiplicities")
    weight = (rows[:, :, None] * cols[:, None, :]).reshape(len(rows), g*h)
    present = np.isfinite(z)
    den = weight @ present.astype(float).reshape(2*runs, -1).T
    if (den <= 0).any() or not np.isfinite(den).all():
        raise ValueError("A resampled run has no usable item")
    num = weight @ np.where(present, z, 0.).reshape(2*runs, -1).T
    scores = (num / den).reshape(-1, 2, runs).mean(axis=-1)
    return scores[:, 1] - scores[:, 0]


def components(d):
    """Exact conditional bootstrap variances for a complete mean contrast grid."""
    if d.ndim != 2 or not d.size or not np.isfinite(d).all():
        raise ValueError("Need a finite two-dimensional table")
    g, h = d.shape
    a = d.mean(1) - d.mean()
    b = d.mean(0) - d.mean()
    e = d - d.mean() - a[:, None] - b[None, :]
    return np.array([a @ a / g**2, b @ b / h**2, (e**2).sum() / (g*h)**2])


def simulate(z, vary_rows, vary_cols, draws=DRAWS, seed=SEED):
    """Independent axis weights for each draw, paired across all runs and steps."""
    if draws < 1:
        raise ValueError("Need at least one draw")
    rng = np.random.default_rng(seed)
    def weights(n, vary):
        if not vary:
            return np.ones((draws, n))
        return rng.multinomial(n, np.full(n, 1/n), size=draws).astype(float)
    rows = weights(z.shape[2], vary_rows)
    cols = weights(z.shape[3], vary_cols)
    # No need to hold a full draw-by-item-by-checkpoint tensor.
    parts = []
    for lo in range(0, draws, 200):
        parts.append(contrast(z, rows[lo:lo+200], cols[lo:lo+200]))
    return np.concatenate(parts)


def report(lane, grid, draws, seed):
    z, point, ci = endpoints(lane, grid)
    g, h = z.shape[-2:]
    natural = contrast(z, np.ones((1,g)), np.ones((1,h)))[0]
    np.testing.assert_allclose(natural, point, rtol=0, atol=1e-14)
    print(f"\n{lane}   {g} × {h}   mean change {natural:+.7f}")
    print(f"item reference [{ci[0]:+.7f}, {ci[1]:+.7f}]")
    for r, c, mode in ((True, False, "rows"), (False, True, "columns"), (True, True, "both")):
        values = simulate(z, r, c, draws, seed)
        a, b = np.percentile(values, [2.5, 97.5])
        ratio = (b-a) / (ci[1]-ci[0])
        print(f"{mode:7} [{a:+.7f}, {b:+.7f}]   width ratio {ratio:.2f}   SD {values.std():.6f}")
    if lane == "steer":
        v = components((z[1]-z[0]).mean(0))
        print(f"Exact two-axis bootstrap SD {np.sqrt(v.sum()):.6f}")
    else:
        print("Missing trial-run entries by step", np.isnan(z).sum((1,2,3)).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Optional original release figures directory")
    parser.add_argument("--grid", type=Path, default=HERE / "grid.npz")
    parser.add_argument("--rebuild", type=Path, help="Create a new numeric grid at an unused path")
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.rebuild is not None and args.root is None:
        parser.error("--rebuild needs --root")
    if args.draws < 2:
        parser.error("Use at least two draws")
    path = args.grid
    if args.root is not None:
        derived = {lane: source_grid(args.root, lane) for lane in SHAPES}
        if args.rebuild is not None:
            path = args.rebuild
            with path.open("xb") as f:
                np.savez_compressed(f, **derived)
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(SHAPES):
            raise ValueError("Grid file must contain two alignment matrices")
        if args.root is not None:
            for lane in SHAPES:
                np.testing.assert_array_equal(f[lane], derived[lane])
            print("Both grids and all checkpoint records match the original JSON.")
        print(f"Paired group resampling · {args.draws} draws · seed {args.seed}")
        for lane in SHAPES:
            report(lane, f[lane], args.draws, args.seed)


if __name__ == "__main__":
    main()
