"""Refit a W28 readout against pair-shuffled training labels."""

import argparse
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from research_track.blocks.B06.experiment import A_B, PICK, ask_rows, shuffled_twin_truth, trace
from research_track.labs import badge, mid_lens

Labels = NDArray[np.int64]
Transform = NDArray[np.float64]
Scores = list[tuple[int, int]]


class Panel(NamedTuple):
    training_truth: Labels
    validation_truth: Labels
    evaluation_truth: Labels
    fit: Callable[[Labels], Transform]
    predict: Callable[[Transform], tuple[Labels, Labels]]


def solve(prepare: Callable[[], Panel], draws: int, seed: int) -> Scores:
    """Return (selected tap, evaluation hits) for the real fit, then for every control."""
    raise NotImplementedError


def _reference(prepare: Callable[[], Panel], draws: int, seed: int) -> Scores:
    panel = prepare()
    rng = np.random.default_rng(seed)
    scores = []
    for trial in range(draws + 1):
        labels = (
            panel.training_truth if trial == 0 else shuffled_twin_truth(panel.training_truth, rng)
        )
        validation, evaluation = panel.predict(panel.fit(labels))
        tap = int(np.count_nonzero(validation == panel.validation_truth, axis=1).argmax())
        hits = int(np.count_nonzero(evaluation[tap] == panel.evaluation_truth))
        scores.append((tap, hits))
    return scores


def _prepare() -> Panel:
    train, validation, evaluation = badge.splits()
    weights = badge.fit_supervised(train, seed=3)
    badge.policy_train(weights, train, 6, "badge", 100)
    train_rows, validation_rows, evaluation_rows = map(ask_rows, (train, validation, evaluation))
    _, _, train_states = trace(weights, train_rows[:, : PICK + 1])
    groups, _ = mid_lens.experts(weights, train_states.reshape(-1, train_states.shape[-1]), 3)
    unembedding = weights["U"][:, A_B]
    direction = unembedding[:, 0] - unembedding[:, 1]
    projections = (groups.transpose(0, 2, 1) @ direction).T
    design = train_states[:, PICK] @ projections

    def taps(rows):
        ids = rows[:, : PICK + 1]
        _, _, post = trace(weights, ids)
        pre = weights["E"][ids[:, PICK]] + weights["P"][PICK]
        return np.stack((post[:, PICK], pre))

    validation_sites, evaluation_sites = map(taps, (validation_rows, evaluation_rows))

    def fit(labels):
        coefficients = mid_lens.coefficients(design, labels)
        return np.einsum("k,kij->ij", coefficients, groups)

    def predict(transform):
        def forced(sites):
            return A_B[(badge.norm(sites @ transform.T)[0] @ unembedding).argmax(axis=-1)]

        return forced(validation_sites), forced(evaluation_sites)

    return Panel(
        np.where(train_rows[:, PICK + 1] == badge.A, 1, -1),
        validation_rows[:, PICK + 1],
        evaluation_rows[:, PICK + 1],
        fit,
        predict,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="Run the worked reference answer")
    parser.add_argument("--draws", type=int, default=256, help="Number of shuffled refits")
    parser.add_argument("--seed", type=int, default=22, help="Random seed for the pair shuffles")
    args = parser.parse_args(argv)
    if args.draws < 1:
        parser.error("--draws must be at least one")
    solver = _reference if args.solution else solve
    try:
        # The starter raises before prepare() trains anything.
        (tap, hits), *controls = solver(_prepare, args.draws, args.seed)
    except NotImplementedError:
        print("Open research_track/blocks/B06/EXERCISE.md and implement solve() in exercise.py.")
        print("Run with --solution when you are ready to compare with the worked answer.")
        return
    null_hits = np.array([count for _, count in controls])
    print(
        f"True-label fit selected {'post-attention' if tap == 0 else 'input'} and scored {hits} test hits."
    )
    print(
        f"Shuffled test hits  min {null_hits.min()}, median {np.median(null_hits):g}, max {null_hits.max()}"
    )
    print(
        f"{np.count_nonzero(null_hits >= hits)}/{len(controls)} shuffled fits tied or exceeded the true-label fit."
    )


if __name__ == "__main__":
    main()
