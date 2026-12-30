"""Reproduce the 96 points on page 7 of the workbook with NumPy and no network.

    python recover.py /path/to/ARENA-Studio-V/Studio/Visibility/v500.npz
    python recover.py /path/to/ARENA-Studio-V --csv page7.csv

The default searches for a course copy from the working directory or beside this
script. Keep the supplied axis.npy next to recover.py. No output file is created
unless --csv is given. The CSV contains one row per held scene, in plotting order.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RELATIVE = Path("Studio/Visibility/v500.npz")


def locate(path):
    if path is not None:
        return path / RELATIVE if path.is_dir() else path
    for root in (Path.cwd(), HERE, *HERE.parents[:3]):
        for candidate in (root / RELATIVE, root / "v500.npz",
                          root / "ARENA-Studio-V" / RELATIVE, root / "ARENA" / RELATIVE):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError("Pass the course root or the full path to Studio/Visibility/v500.npz")


def contrast(values):
    """Average of the two covered cases minus the average of the two visible ones."""
    # The first side is the colored panel. The second side is the queried panel.
    # A query is covered exactly when the two sides differ.
    hidden = values[:, 0, 1] + values[:, 1, 0]
    visible = values[:, 0, 0] + values[:, 1, 1]
    return (hidden - visible) / 2


def recover(path):
    with np.load(path, allow_pickle=False) as tape:
        last, logits = tape["last"], tape["logits"]
        if last.shape != (128, 2, 2, 2, 2, 960) or logits.shape != (*last.shape[:-1], 3):
            raise ValueError("Expected the original SmolVLM-500M two-book tape")
        np.testing.assert_array_equal(tape["letters"], [330, 389, 340])
        # Training A/B/C = red/blue/hidden. Evaluation A/B/C = hidden/blue/red.
        # The final two token IDs encode the fixed answer prefix.
        np.testing.assert_array_equal(
            tape["ids"][:, [88, 92, 96, -2, -1]],
            [[2382, 4461, 5631, 19842, 42]] * 2 + [[5631, 4461, 2382, 19842, 42]] * 2,
        )

    # Axes are scene, display, book, query, site, coordinate (or letter).
    # Fit the ordinary mean-difference probe before looking at any held score.
    fit = last[:32, :, 0, :, 1].astype(np.float64)
    axis = contrast(fit).mean(axis=0)
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length == 0:
        raise ValueError("The training contrast has no finite direction")
    axis /= length
    saved = np.load(HERE / "axis.npy", allow_pickle=False)
    np.testing.assert_allclose(axis, saved, atol=1e-12, rtol=0, equal_nan=False)
    print(f"Frozen axis agrees with axis.npy. Max absolute error {np.max(abs(axis-saved)):.3g}")

    held = last[32:, :, 1, :, 1].astype(np.float64)
    letters = logits[32:, :, 1, :, 1].astype(np.float64)
    x = contrast(held @ axis)
    # Take the stronger color competitor within each request before averaging.
    y = contrast(letters[..., 0] - np.maximum(letters[..., 1], letters[..., 2]))
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Nonfinite held observation")
    return x, y


def report(x, y):
    print(f"Probe positive and letter margin negative on {np.sum((x > 0) & (y < 0))}/96 scenes")
    for label, rows in (("pooled", slice(None)), ("red", slice(0, None, 2)),
                        ("blue", slice(1, None, 2))):
        r = np.corrcoef(x[rows], y[rows])[0, 1]
        print(f"{label:6}  scenes {len(x[rows]):2}  Pearson r {r:+.8f}")
    print("The 48 layouts each appear twice. Keep both colors together when resampling.")


def write_csv(stream, x, y):
    writer = csv.writer(stream)
    writer.writerow(["scene_id", "layout_id", "color", "probe_contrast", "letter_margin_contrast"])
    for scene, (a, b) in enumerate(zip(x, y, strict=True), start=32):
        writer.writerow([scene, scene // 2, ("red", "blue")[scene % 2], float(a), float(b)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("course", type=Path, nargs="?", help="Course root or v500.npz file")
    parser.add_argument("--csv", type=Path, metavar="FILE", help="Export to a new CSV file")
    args = parser.parse_args()
    try:
        x, y = recover(locate(args.course))
        report(x, y)
        if args.csv is not None:
            with args.csv.open("x", encoding="utf-8", newline="") as stream:
                write_csv(stream, x, y)
            print(f"Wrote {args.csv}")
    except FileExistsError:
        parser.error(f"Refusing to overwrite {args.csv}. Choose a new CSV path.")
    except (OSError, KeyError, ValueError, AssertionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
