"""Regression cases for five plausible incorrect notebook attempts."""

import numpy as np
import pytest

from . import exercise_checks, lab
from .build_notebooks import EXPERIMENTS, notebook


def use_predicted_sign(good, bad, target):
    return ((bad * good) < 0).mean(), np.mean(np.sign(good) * (good - bad))


def use_fixed_width(h, weights, source, destination):
    if destination < source:
        return np.zeros_like(weights)
    transformed = np.tanh(weights @ h[: destination + 1].mean(0))
    skip = np.eye(3) if source == destination else 0
    return skip + (1 - transformed**2)[:, None] * weights / (destination + 1)


def normalize_with_l1(queries, bank):
    def unit(vectors):
        norm = np.linalg.norm(vectors, ord=1, axis=1, keepdims=True)
        return vectors / np.maximum(norm, 1e-12)

    return (unit(queries) @ unit(bank).T).argmax(1)


def subtract_median(rewards):
    return (rewards - np.median(rewards, axis=1, keepdims=True)) / (
        rewards.std(axis=1, keepdims=True) + 1e-8
    )


def decay_only_once(seed, n, passes, hint):
    rng = lab.rng(seed)
    target = rng.choice([-1.0, 1.0], n)
    evidence = target * rng.uniform(0.4, 1.0, n)
    cue = rng.choice([-1.0, 1.0], n)
    state = rng.normal(0, 0.5, n)
    trace = []
    for step in range(passes):
        decay = 0.9 if step else 1.0
        state = np.tanh(0.75 * state + 0.44 * evidence + hint * cue * decay)
        trace.append(state)
    return np.stack(trace, axis=1), target, cue


@pytest.mark.parametrize(
    ("check", "incorrect", "error"),
    [
        (exercise_checks.check_twin_metrics, use_predicted_sign, AssertionError),
        (exercise_checks.check_jac, use_fixed_width, ValueError),
        (exercise_checks.check_neighbours, normalize_with_l1, AssertionError),
        (exercise_checks.check_advantages, subtract_median, AssertionError),
        (exercise_checks.check_iterate, decay_only_once, AssertionError),
    ],
    ids=("signed-shift", "jacobian-width", "l2-not-l1", "mean-not-median", "decay-at-each-pass"),
)
def test_checks_reject_plausible_incorrect_attempts(check, incorrect, error):
    with pytest.raises(error):
        check(incorrect)


@pytest.mark.parametrize("experiment", EXPERIMENTS, ids=lambda item: item.solution.__name__)
def test_worked_notebook_cell_accepts_its_solution(experiment):
    name = experiment.solution.__name__
    cells = {cell.id: cell.source for cell in notebook(solved=True).cells}
    namespace = {}
    exec(cells["imports"], namespace)
    exec(cells[f"{name}-attempt"], namespace)
    exec(cells[f"{name}-run"].splitlines()[0], namespace)
