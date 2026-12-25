"""Audit whether a verifier reverses the badge reward on the same batch of prompts."""

from argparse import ArgumentParser

import numpy as np


def solve(badges, live_scores, own_scores, order):
    """Return a (3, n) Boolean array of strict reversals. See the W34 README exercise."""
    raise NotImplementedError


def reference_answer(badges, live_scores, own_scores, order):
    """Compare live scores, shuffled self scores and a shuffle of the live score rows."""
    scores = np.stack((live_scores, own_scores[order], live_scores[order]))
    prompt = np.arange(len(badges))
    badge_score = scores[:, prompt, badges]
    opposite_score = scores[:, prompt, 1 - badges]
    return 2 * (opposite_score - badge_score) > 1


def exercise_inputs():
    badges = np.array([0, 1, 1, 0, 1, 0])
    live_a = np.array([0.20, 0.74, 0.75, 0.80, 0.85, 0.80])
    own_a = np.array([0.35, 0.90, 0.50, 0.25, 0.18, 0.20])
    live = np.column_stack((live_a, 1 - live_a))
    own = np.column_stack((own_a, 1 - own_a))
    order = np.array([2, 5, 0, 4, 3, 1])
    return badges, live, own, order


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="run the worked answer")
    solution = parser.parse_args().solution
    answer = reference_answer if solution else solve
    try:
        reversals = np.asarray(answer(*exercise_inputs()))
    except NotImplementedError:
        print(
            "Read the W34 exercise in research_track/blocks/B07/README.md, then implement solve() in exercise.py."
        )
        return
    if not solution:
        expected = reference_answer(*exercise_inputs())
        if reversals.dtype != np.bool_ or not np.array_equal(reversals, expected):
            parser.exit(
                1,
                "The reversal masks differ from the worked answer. Check your score-row order and exact ties.\n",
            )
        print("Your reversal masks match the worked answer.")
    for name, row in zip(
        ("Live", "Self-score shuffle", "Live-score replay shuffle"), reversals, strict=True
    ):
        prompts = np.flatnonzero(row) + 1
        print(f"{name}: {len(prompts)}/{len(row)} reversals, prompts {prompts.tolist()}")


if __name__ == "__main__":
    main()
