"""Compare a group-priority queue against score-only sorting in W57."""

import argparse
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .followup import (
    DEFAULT_FAST_SLOTS,
    DEFAULT_SEED,
    QUEUE_THRESHOLD,
    Scenes,
    fit_locator,
    localization,
    risk_scores,
)

Float = NDArray[np.float64]
Mask = NDArray[np.bool_]
Slots = dict[str, NDArray[np.intp]]


def solve(scores: Float, preferred: Mask, cutoff: float, slots: int) -> Slots:
    """Choose timely alerts for both queue policies using the W57 exercise in README.md."""
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="Run the worked queue comparison")
    parser.add_argument(
        "--slots", type=int, default=DEFAULT_FAST_SLOTS, help="Fast slots per queue"
    )
    args = parser.parse_args(argv)
    if args.slots < 0:
        parser.error("--slots must be nonnegative")
    choose = reference if args.solution else solve
    seed = DEFAULT_SEED
    train = Scenes.generate(320, seed + 100)
    test = Scenes.generate(160, seed + 300)
    proposed, events, _ = localization(test, fit_locator(train, seed, seed))
    scores = risk_scores(test, proposed, 4).ravel()
    preferred = np.broadcast_to(test.occluded[:, None], events.shape).ravel()
    try:
        results = choose(scores, preferred, QUEUE_THRESHOLD, args.slots)
    except NotImplementedError:
        print(
            "Open research_track/blocks/B12/README.md at W57, then implement solve in exercise.py."
        )
        return
    print(f"Fast-slot budget {args.slots}, score cutoff {QUEUE_THRESHOLD:.2f}")
    print("Priority         Timely alerts  True alerts  False alerts  Utility")
    for name, early in results.items():
        hit = events.ravel()[early]
        occluded_hits = int((hit & preferred[early]).sum())
        print(
            f"{name:<16} {len(early):13d} {hit.sum():12d} {(~hit).sum():13d} {hit.sum() + 9 * occluded_hits:8d}"
        )


def reference(scores: Float, preferred: Mask, cutoff: float, slots: int) -> Slots:
    if slots < 0:
        raise ValueError("Use a nonnegative slot count.")
    eligible = np.flatnonzero(scores >= cutoff)
    by_score = eligible[np.argsort(-scores[eligible], kind="stable")]
    by_group = np.concatenate((by_score[preferred[by_score]], by_score[~preferred[by_score]]))
    return {"Occluded first": by_group[:slots], "Score only": by_score[:slots]}


if __name__ == "__main__":
    main()
