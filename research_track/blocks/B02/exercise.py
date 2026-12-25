"""Estimate the first sustained excess cue gap against a matched training control."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from research_track.blocks.B02.shortcut import measure_rec, onset
from research_track.labs import badge

Bracket = list[int] | None
Answer = tuple[Bracket, Bracket]
Check = Callable[[Sequence[int], Sequence[float], Sequence[float]], Answer]


def solve(steps: Sequence[int], gaps_90: Sequence[float], gaps_50: Sequence[float]) -> Answer:
    """Return the raw 90% bracket and the matched 90%-minus-50% bracket."""
    raise NotImplementedError


def reference(steps: Sequence[int], gaps_90: Sequence[float], gaps_50: Sequence[float]) -> Answer:
    raw = [{"step": step, "cue_gap": gap} for step, gap in zip(steps, gaps_90, strict=True)]
    excess = [
        {"step": step, "cue_gap": favored - control}
        for step, favored, control in zip(steps, gaps_90, gaps_50, strict=True)
    ]
    return onset(raw), onset(excess)


def check(answer: Check) -> None:
    steps = (0, 1, 10, 30, 90, 175)
    gaps_90 = (0.75, 0.75, 1.0, 0.75, 1.0, 1.125)
    gaps_50 = (0.75, 0.75, 0.25, 0.75, 0.5, 0.5)
    assert answer(steps, gaps_90, gaps_50) == ([0, 0], [30, 90]), (
        "Subtract at the same save, check two consecutive saves, and report a bracket."
    )
    assert answer(steps, gaps_90, gaps_90) == ([0, 0], None), (
        "A model compared with itself must have zero excess at every save."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="Run the worked answer.")
    answer = reference if parser.parse_args().solution else solve
    try:
        check(answer)
    except NotImplementedError:
        print("Open research_track/blocks/B02/README.md at W09, then fill in solve in exercise.py.")
        return
    control = measure_rec(badge.initialize(3), 0.5, 19)
    favored = measure_rec(badge.initialize(3), 0.9, 19)
    raw, excess = answer(
        [row["step"] for row in favored],
        [row["cue_gap"] for row in favored],
        [row["cue_gap"] for row in control],
    )
    print(f"Checks passed. Seed 3 raw bracket {raw}; matched excess bracket {excess}.")


if __name__ == "__main__":
    main()
