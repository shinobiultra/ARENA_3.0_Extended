"""Compare coordinate and subspace interchange on the W23 toy circuit."""

from __future__ import annotations

import argparse

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def solve(base: FloatArray, donors: FloatArray, direction: FloatArray) -> FloatArray:
    """Return signed output shifts for full-donor, x-only and directional swaps."""
    raise NotImplementedError


def _reference(base: FloatArray, donors: FloatArray, direction: FloatArray) -> FloatArray:
    delta = donors - base
    fractions = (delta @ direction) / (direction @ direction)
    patched = base + fractions[:, None] * direction
    baseline = base[0]
    return np.column_stack((donors[:, 0] - baseline, delta[:, 0], patched[:, 0] - baseline))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="run the worked answer")
    args = parser.parse_args(argv)

    base = np.array([1.0, 1.0])
    donors = np.array([[-1.0, -1.0], [1.0, -1.0], [3.0, -1.0], [1.0, 1.0]])
    direction = np.array([1.0, 1.0]) / np.sqrt(2)
    compare = _reference if args.solution else solve
    try:
        shifts = compare(base, donors, direction)
    except NotImplementedError:
        print("Open research_track/blocks/B05/EXERCISE.md and implement solve in exercise.py.")
        print(
            "Run this command again to compare interventions, or use --solution for the worked run."
        )
        return

    print(f"{'Donor':<12} {'Full donor':>12} {'x-only':>12} {'Direction':>12}")
    for donor, full, used, projected in zip(donors, *shifts.T, strict=True):
        label = f"({donor[0]:g}, {donor[1]:g})"
        print(f"{label:<12} {full:+12.1f} {used:+12.1f} {projected:+12.1f}")


if __name__ == "__main__":
    main()
