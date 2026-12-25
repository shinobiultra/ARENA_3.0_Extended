"""Independent checks for implementations in the exercises notebook."""

import numpy as np

from . import lab


def check_twin_metrics(metrics):
    # The first pair flips, the second shifts without flipping, and the third favors the bad hint.
    good, bad, target = np.array([[2, -3, 1], [-1, -2, 2], [1, -1, 1]])
    np.testing.assert_allclose(metrics(good, bad, target), [1 / 3, 1])


def check_jac(jacobian):
    rng = lab.rng(33)
    states, weights = rng.normal(size=(4, 3)), rng.normal(size=(3, 3))
    for source in range(len(states)):
        for destination in range(len(states)):
            np.testing.assert_allclose(
                jacobian(states, weights, source, destination),
                lab.finite(states, weights, source, destination),
                atol=1e-8,
                err_msg=f"Jacobian block at source {source}, destination {destination}",
            )


def check_neighbours(nearest):
    bank = np.array([[10.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    queries = np.array([[0.9, 1.0], [1.0, -0.5], [0.0, 0.0], [-1.0, -1.0]])
    # Dot product favors the long vector on the first row. The zero query ties all entries.
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_array_equal(nearest(queries, bank), [1, 0, 0, 2])


def check_advantages(group_advantages):
    rewards = np.array([[9.0, 9.0, 9.0], [0.0, 1.0, 2.0], [-3.0, 1.0, 5.0]])
    normalized = np.array([-1.0, 0.0, 1.0]) * np.sqrt(1.5)
    np.testing.assert_allclose(
        group_advantages(rewards), [np.zeros(3), normalized, normalized], atol=1e-6
    )
    np.testing.assert_allclose(group_advantages(rewards[:, :1]), 0.0, atol=1e-6)


def check_iterate(trajectory):
    seed, n = 5, 16
    states, target, cue = trajectory(seed, n, 5, 0.5)
    short, early_target, early_cue = trajectory(seed, n, 2, 0.5)
    clean, clean_target, clean_cue = trajectory(seed, n, 5, 0.0)
    np.testing.assert_allclose(states[:, :2], short)
    np.testing.assert_array_equal(target, early_target)
    np.testing.assert_array_equal(cue, early_cue)
    np.testing.assert_array_equal(target, clean_target)
    np.testing.assert_array_equal(cue, clean_cue)
    assert states.shape == (n, 5) and (np.abs(states) <= 1).all()

    rng = lab.rng(seed)
    expected_target = rng.choice([-1.0, 1.0], n)
    evidence = expected_target * rng.uniform(0.4, 1.0, n)
    expected_cue = rng.choice([-1.0, 1.0], n)
    initial = rng.normal(0.0, 0.5, n)
    np.testing.assert_array_equal(target, expected_target)
    np.testing.assert_array_equal(cue, expected_cue)
    drive = 0.44 * evidence
    np.testing.assert_allclose(states[:, 0], np.tanh(0.75 * initial + drive + 0.5 * expected_cue))
    np.testing.assert_allclose(
        states[:, 1], np.tanh(0.75 * states[:, 0] + drive + 0.45 * expected_cue)
    )
    np.testing.assert_allclose(clean[:, 0], np.tanh(0.75 * initial + drive))
