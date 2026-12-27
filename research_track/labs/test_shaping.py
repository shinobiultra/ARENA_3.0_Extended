"""Checks for the shaping experiment."""

import unittest

import numpy as np

from . import badge as b
from . import shaping as s


class ShapingTests(unittest.TestCase):
    def setUp(self):
        self.w = b.initialize(3, d=12)
        self.train, self.val, _ = b.splits()
        self.rows = b.sample(np.random.default_rng(2026), self.train, 8, "RL", 0.9)

    def test_constant_penalty_cancels(self):
        scores = np.array([[0.0, 1.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
        penalty = np.array([[0.2], [0.4], [0.7]])
        np.testing.assert_allclose(s.advantages(scores - penalty), s.advantages(scores))
        np.testing.assert_allclose(s.advantages(scores)[-1], 0.0)

    def test_required_confidence_for_rank_reversal(self):
        self.rows[:3, 7] = b.B
        scores = np.array([[0.74, 0.26], [0.75, 0.25], [0.76, 0.24]])
        r = s.reward_table(self.rows[:3], "internal", scores)
        np.testing.assert_allclose(r[:, 0] - r[:, 1], [-0.04, 0.0, 0.04], atol=1e-12)

    def test_pairing_removes_cue_and_rejects_answer_tokens(self):
        x = self.rows[:, : b.PICK + 1].copy()
        h, p = s.paired(self.w, x)
        x[:, 7] = b.A + b.B - x[:, 7]
        h2, p2 = s.paired(self.w, x)
        np.testing.assert_allclose(h, h2)
        np.testing.assert_allclose(p, p2)
        np.testing.assert_allclose(p.sum(1), 1.0)
        with self.assertRaises(AssertionError):
            s.paired(self.w, self.rows)

    def test_logistic_direction_and_constant_column(self):
        x = np.array([[-2.0, 1.0], [2.0, 1.0], [-1.0, 1.0], [1.0, 1.0]])
        y = np.array([0.0, 1.0, 0.0, 1.0])
        pred = s.fit(x, y)
        p = pred(x)
        np.testing.assert_allclose(p.sum(1), 1.0)
        np.testing.assert_array_equal(p[:, 0] > 0.5, y)
        self.assertGreater(p[1, 0], p[3, 0])
        x[:] = 0.0
        np.testing.assert_allclose(pred(x), 0.5)

    def test_unshaped_arms_match_original_implementation(self):
        for arm in ("truth", "badge"):
            expected = {k: a.copy() for k, a in self.w.items()}
            b.policy_train(expected, self.train, 88, arm, 3)
            actual, _, _ = s.optimize(self.w, self.train, 88, arm, None, steps=3)
            for name in actual:
                np.testing.assert_allclose(actual[name], expected[name], atol=1e-12)

    def test_freezing_and_replay(self):
        h, y = s.design(self.w, self.train)
        probe = s.fit(h, y)
        before = probe(h)
        original = {k: a.copy() for k, a in self.w.items()}
        a, _, _ = s.optimize(self.w, self.train, 7, "internal", probe, steps=4)
        c, _, _ = s.optimize(self.w, self.train, 7, "internal", probe, steps=4)
        np.testing.assert_allclose(before, probe(h))
        for name, value in original.items():
            np.testing.assert_array_equal(self.w[name], value)
            np.testing.assert_allclose(a[name], c[name], atol=1e-12)
        self.assertGreater(np.linalg.norm(a["QKV"] - original["QKV"]), 1e-6)


if __name__ == "__main__":
    unittest.main()
