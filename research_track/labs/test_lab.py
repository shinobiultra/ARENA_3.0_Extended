"""Checks for the lab experiment."""

import unittest

import numpy as np

from .lab import (
    advantages,
    block,
    filtering,
    finite,
    history,
    iterate,
    jac,
    monitor,
    neighbours,
    objective_grad,
    retrieval,
    rng,
    softmax,
    verbalize,
)


class Checks(unittest.TestCase):
    def test_feature_use(self):
        rows = history(0, 0.95)
        self.assertAlmostEqual(rows[0, 0], rows[1, 0])
        self.assertGreater(rows[0, 2], rows[1, 2])

    def test_reproducibility(self):
        np.testing.assert_array_equal(history(0, 0.5), history(0, 0.5))

    def test_all_sixteen_blocks(self):
        r = rng(33)
        h, W = r.normal(size=(4, 3)), r.normal(size=(3, 3))
        for t in range(4):
            for u in range(4):
                np.testing.assert_allclose(jac(h, W, t, u), finite(h, W, t, u), atol=1e-8)

    def test_sum_convention(self):
        r = rng(31)
        W, h = r.normal(size=(4, 4)), r.normal(size=(4, 4))
        J = np.mean([sum(jac(h, W, i, j) for j in range(i, 4)) for i in range(4)], axis=0)
        v = r.normal(size=4)
        delta = (block(h + 1e-5 * v, W) - block(h - 1e-5 * v, W)).mean(0) / 2e-5
        np.testing.assert_allclose(J @ v, delta, atol=1e-8)

    def test_recombination_control(self):
        _, good = filtering()
        _, shuffled = filtering(shuffle=True)
        self.assertEqual(good[0], shuffled[0])
        self.assertLess(good[2], shuffled[2])

    def test_retrieval(self):
        bank = np.array([[10.0, 0.0], [1.0, 1.0]])
        self.assertEqual(neighbours(np.array([[0.9, 1.0]]), bank)[0], 1)
        self.assertEqual(retrieval(strength=0)[-1], 0.0)
        self.assertEqual(retrieval(strength=0)[0], retrieval(strength=2)[0])

    def test_advantages(self):
        a = advantages(np.array([[4.0, 4.0], [1.0, 2.0]]))
        np.testing.assert_allclose(a, [[0, 0], [-1, 1]], atol=1e-7)

    def test_grad(self):
        # Includes positive and negative advantages on both sides of clipping.
        z = np.array([[0.7, -0.6, 0.1], [0.2, 0.07, 0.0]])
        old = np.full((2, 3), 1 / 3)
        ref = softmax(-z)
        acts = np.array([[0, 1, 2, 0, 1], [1, 2, 1, 2, 0]])
        adv = advantages(np.array([[1.0, -1.0, 0.0, -1.0, 1.0], [2.0, -3.0, 1.0, 0.0, 0.0]]))
        f = lambda t: objective_grad(t, ref, old, acts, adv, beta=0.18)
        _, g = f(z)
        for idx in np.ndindex(z.shape):
            dz = np.zeros_like(z)
            dz[idx] = 1e-6
            self.assertAlmostEqual((f(z + dz)[0] - f(z - dz)[0]) / 2e-6, g[idx], places=7)

    def test_decoder_conflict(self):
        a, b = verbalize(offset=1)
        self.assertLess(b[0], a[0])
        self.assertLess(b[1], a[1])

    def test_zero_signal(self):
        a, b = verbalize(groups=1, epochs=3)
        np.testing.assert_allclose(a, b)

    def test_monitor_target(self):
        y, signals, acc = monitor(2, 120, 5)
        h, goal, c = iterate(2, 120, 5, 0.5)
        z, goal2, c2 = iterate(2, 120, 5, 0.0)
        np.testing.assert_equal(goal, goal2)
        np.testing.assert_equal(c, c2)
        np.testing.assert_equal(y, (h[:, -1] * z[:, -1] < 0))
        self.assertEqual(signals['trace'].shape, (120, 5))
        self.assertEqual(acc, np.mean(goal == np.sign(h[:, -1])))


if __name__ == "__main__":
    unittest.main()
