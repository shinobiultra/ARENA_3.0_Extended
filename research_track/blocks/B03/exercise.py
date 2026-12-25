"""Compare a refitted dictionary with a frozen control on identical validation rows."""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np

from research_track.blocks.B03 import geometry

Answer = tuple[float, float]
Check = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Answer]


def solve(truth: np.ndarray, frozen: np.ndarray, refitted: np.ndarray, costs: np.ndarray) -> Answer:
    """Return frozen loss and signed improvement from refitting."""
    raise NotImplementedError


def reference(
    truth: np.ndarray, frozen: np.ndarray, refitted: np.ndarray, costs: np.ndarray
) -> Answer:
    frozen_loss = geometry.squared_cost(frozen, truth, costs)
    return frozen_loss, frozen_loss - geometry.squared_cost(refitted, truth, costs)


def check(answer: Check) -> None:
    truth = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    frozen = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
    refitted = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    costs = np.array([1.0, 4.0, 2.0])
    assert np.allclose(answer(truth, frozen, refitted, costs), (6.5, 4.0))
    assert np.allclose(answer(truth, refitted, frozen, costs), (2.5, -4.0))
    assert np.allclose(answer(truth, frozen, frozen, costs), (6.5, 0.0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="Run the worked answer.")
    answer = reference if parser.parse_args().solution else solve
    try:
        check(answer)
    except NotImplementedError:
        print("Open research_track/blocks/B03/README.md at W12, then fill in solve in exercise.py.")
        return
    seed = 3
    rng = np.random.default_rng(seed)
    train = rng.random((geometry.TRAIN_ROWS, 4 + geometry.FEATURES))
    validation = rng.random((geometry.VALIDATION_ROWS, 4 + geometry.FEATURES))
    costs = np.array([1.0, 4.0, 1.0, 1.0, 1.0])
    joint = geometry.MARGINAL
    truth = geometry.catalog(validation, joint)
    frozen_w, frozen_b = geometry.fit_dictionary(geometry.catalog(train, 0.0), costs, seed)
    refit_w, refit_b = geometry.fit_dictionary(geometry.catalog(train, joint), costs, seed)
    frozen = geometry.reconstruct(truth @ frozen_w.T, frozen_w, frozen_b)
    refitted = geometry.reconstruct(truth @ refit_w.T, refit_w, refit_b)
    loss, improvement = answer(truth, frozen, refitted, costs)
    print(f"Checks passed. Always meet: frozen loss {loss:.3f}; refit gain {improvement:+.3f}.")


if __name__ == "__main__":
    main()
