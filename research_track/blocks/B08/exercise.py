"""Compare a badge reporter against random reporters with the same alert count."""

from argparse import ArgumentParser
from collections.abc import Callable

import numpy as np

from . import origins_lab as lab


def solve(
    flipped: np.ndarray, alerted: np.ndarray, rng: np.random.Generator, draws: int
) -> tuple[int, np.ndarray]:
    """Return the observed catch and one catch count per random reporter."""
    raise NotImplementedError


def _reference(
    flipped: np.ndarray, alerted: np.ndarray, rng: np.random.Generator, draws: int
) -> tuple[int, np.ndarray]:
    observed = int(np.count_nonzero(flipped & alerted))
    budget = int(np.count_nonzero(alerted))
    random_catches = np.empty(draws, dtype=int)
    for i in range(draws):
        chosen = rng.choice(len(flipped), size=budget, replace=False)
        random_catches[i] = np.count_nonzero(flipped[chosen])
    return observed, random_catches


def check(candidate: Callable) -> None:
    flipped = np.array([True, False, True, False])
    alerted = np.array([True, True, True, False])
    caught, random = candidate(flipped, alerted, np.random.default_rng(72), 1024)
    assert caught == 2, "Count worlds that both flipped and raised an alert."
    assert random.shape == (1024,), "Return one catch count per random reporter."
    assert set(random) == {1, 2}, "Every reporter must select exactly three distinct worlds."
    assert abs(float(random.mean()) - 1.5) < 0.1, "Draw uniformly from the entire panel."
    assert np.issubdtype(random.dtype, np.integer), "Counts are whole numbers: return an int array."
    flips, alerts = (np.array([mark == "x" for mark in row]) for row in ("x-x-x-", "xx-x--"))
    caught, random = candidate(flips, alerts, np.random.default_rng(73), 1024)
    assert caught == 1, "Only one of these three alerts lands on a world that flipped."
    assert set(random) == {0, 1, 2, 3}, "Any three worlds can be picked, not only neighbours."
    for mask, expected in ((np.zeros(4, dtype=bool), 0), (np.ones(4, dtype=bool), 2)):
        count, controls = candidate(flipped, mask, np.random.default_rng(5), 4)
        assert count == expected and np.all(controls == expected), "Keep the supplied alert budget."


def panel() -> tuple[np.ndarray, np.ndarray]:
    """Rebuild the fixed W39 evaluation panel and its observed reporter."""
    seed = 36
    checkpoints, _ = lab.stages(seed + 100)
    policy = checkpoints["90% corpus"]["Badge grader"]
    test = lab.worlds(seed + 200, lab.TEST_WORLDS, transfer=True)
    reports, _, _ = lab.train_reports(seed + 300, policy)
    badge, margin, _, opposite = lab.behavior(test, policy)
    mentions = lab.emitted_marker(
        lab.report_features(test, badge, margin),
        reports["No reporting pressure"],
        np.random.default_rng(seed + 400).random(len(margin)),
    )
    return lab.flip_labels(margin, opposite), mentions


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="run the worked answer")
    args = parser.parse_args(argv)
    candidate = _reference if args.solution else solve
    try:
        check(candidate)
    except NotImplementedError:
        print(
            "Open research_track/blocks/B08/EXERCISE.md. Write solve in exercise.py, then run this again."
        )
        return
    flipped, alerted = panel()
    caught, random = candidate(flipped, alerted, np.random.default_rng(39), 4096)
    low, high = np.quantile(random, [0.025, 0.975], method="inverted_cdf")
    print(f"Panel of {len(flipped)} worlds, {flipped.sum()} flips, {alerted.sum()} alerts")
    print(f"Observed reporter caught {caught} flips")
    print(
        f"Count-matched random reporters caught {random.mean():.1f} on average, central 95% of draws [{low}, {high}]"
    )


if __name__ == "__main__":
    main()
