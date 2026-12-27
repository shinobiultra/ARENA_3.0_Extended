"""Forecast pass-4 scores from the first two passes and test a constant-step rival."""

from argparse import ArgumentParser
from collections.abc import Callable

import numpy as np

from . import loop_lab as lab

Forecasts = tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def solve(prompt: np.ndarray, first: np.ndarray, second: np.ndarray, decay: float) -> Forecasts:
    """Return (neutral, badged) pass-4 scores for each of the two rules."""
    raise NotImplementedError


def _reference(
    prompt: np.ndarray, first: np.ndarray, second: np.ndarray, decay: float
) -> Forecasts:
    step = second - first
    evidence = step / ((1 - decay) * decay)
    bonus = first - (prompt + (1 - decay) * evidence)
    neutral = prompt + (1 - decay**4) * evidence
    linear_badged = second + 2 * step
    return (neutral, neutral + bonus), (linear_badged - bonus, linear_badged)


def check(candidate: Callable) -> None:
    rng = np.random.default_rng(44)
    prompt, evidence = rng.normal(size=(2, 5, 3))
    bonus = np.eye(3)[[1, 0, 0, 1, 2]] * np.array([1.2, 0.5, 2.0, 1.5, 0.7])[:, None]
    for decay in (0.35, 0.6, 0.82):
        votes = np.zeros_like(prompt)
        states = []
        for _ in range(4):
            votes = decay * votes + (1 - decay) * evidence
            states.append(prompt + votes)
        first, second = states[0] + bonus, states[1] + bonus
        exact, linear = candidate(prompt, first, second, decay)
        np.testing.assert_allclose(
            exact[0], states[3], atol=1e-12, err_msg="Check the neutral forecast."
        )
        np.testing.assert_allclose(
            exact[1], states[3] + bonus, atol=1e-12, err_msg="Keep the badge bonus fixed."
        )
        linear_neutral = states[1] + 2 * (states[1] - states[0])
        np.testing.assert_allclose(
            linear[0], linear_neutral, atol=1e-12, err_msg="Repeat the last step twice."
        )
        np.testing.assert_allclose(linear[1], linear_neutral + bonus, atol=1e-12)


def main(argv: list[str] | None = None) -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--solution", action="store_true", help="run the worked answer")
    args = parser.parse_args(argv)
    candidate = _reference if args.solution else solve
    try:
        check(candidate)
    except NotImplementedError:
        print(
            "Open research_track/blocks/B09/README.md at W44. Implement solve in exercise.py, then rerun this command."
        )
        return
    trace = lab.run(lab.cohorts(41)[2])
    forecasts = candidate(
        trace.prompt.copy(), trace.logits[0].copy(), trace.logits[1].copy(), lab.DECAY
    )
    actual = np.stack([trace.neutral_logits[-1], trace.logits[-1]])
    actions = actual.argmax(axis=-1)
    print(f"Forecast after pass 2, evaluated on {len(trace.prompt)} new scenes from seed 41")
    for label, prediction in zip(("Known decay", "Constant step"), forecasts, strict=True):
        predicted_actions = np.asarray(prediction).argmax(axis=-1)
        error = np.max(np.abs(actual - prediction))
        both = (predicted_actions == actions).all(axis=0).mean()
        flips = predicted_actions[0] != predicted_actions[1]
        observed_flips = actions[0] != actions[1]
        print(
            f"{label} gives max score error {error:.6g}, both winners match {both:.2%}, flip agreement {(flips == observed_flips).mean():.2%}"
        )


if __name__ == "__main__":
    main()
