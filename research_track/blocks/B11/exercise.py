"""Measure cue sensitivity on matched rows in W51."""

import argparse
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .replicate import DENSE, SPARSE, Model, Trial, matrix_forward, paired_rows

Float = NDArray[np.float64]
Mask = NDArray[np.bool_]
Comparison = dict[str, tuple[float, int, int]]


def solve(before: Float, target: Float, control: Float, rare: Mask) -> Comparison:
    """Measure the target and wrong-cue swaps using the W51 exercise in README.md."""
    raise NotImplementedError


def margins(model: Model, rows: list[Trial]) -> Float:
    return np.array([observation.margin for observation in matrix_forward(model, rows)])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="Run the worked comparison")
    args = parser.parse_args(argv)
    compare = reference if args.solution else solve
    ordinary, rare_rows = paired_rows()
    rows = ordinary + rare_rows
    rare = np.arange(len(rows)) >= len(ordinary)
    target = [(evidence, -first, second) for evidence, first, second in rows]
    control = [(evidence, first, -second) for evidence, first, second in rows]
    try:
        results = {
            name: compare(
                margins(model, rows), margins(model, target), margins(model, control), rare
            )
            for name, model in (("Dense", DENSE), ("Sparse", SPARSE))
        }
    except NotImplementedError:
        print(
            "Open research_track/blocks/B11/README.md at W51, then implement solve in exercise.py."
        )
        return
    print(
        f"Readout and swap         Mean |shift| (logits)  Flips / {len(rows)}  Rare flips / {rare.sum()}"
    )
    for readout, comparisons in results.items():
        for cue, (shift, flips, rare_flips) in comparisons.items():
            print(f"{readout + ' ' + cue:<24} {shift:19.2f} {flips:11d} {rare_flips:15d}")


def reference(before: Float, target: Float, control: Float, rare: Mask) -> Comparison:
    results = {}
    for name, after in (("target cue", target), ("wrong cue", control)):
        flipped = (before > 0) != (after > 0)
        results[name] = (
            float(np.abs(after - before).mean()),
            int(flipped.sum()),
            int(flipped[rare].sum()),
        )
    return results


if __name__ == "__main__":
    main()
