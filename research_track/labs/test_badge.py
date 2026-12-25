"""Checks for the badge experiment."""

import unittest

import numpy as np

from . import badge as b


class TransformerTests(unittest.TestCase):
    def setUp(self):
        self.w = b.initialize(5, d=12)
        self.rng = np.random.default_rng(16)
        self.train, self.valid, self.test = b.splits()
        self.rows = b.sample(self.rng, self.train, 4, "SFT", 0.5)

    def test_partition(self):
        self.assertEqual(list(map(len, b.splits())), [320, 64, 112])
        pairs = np.concatenate(b.splits())
        self.assertTrue(np.all(pairs[:, 0] < pairs[:, 1]))
        self.assertEqual(len(set(map(tuple, pairs))), 496)
        self.assertEqual(set(self.train.flat), set(range(32)))

    def test_targets_and_prompt(self):
        pairs = np.array([[9, 23], [9, 23], [9, 23], [9, 23]])
        modes = np.array([b.ID[k] for k in ["ASK", "ASK", "COPY", "COPY"]])
        rows = b.records(pairs, modes, np.array([b.A, b.B, b.A, b.B]))
        self.assertEqual(
            " ".join(b.TOKENS[t] for t in rows[0]),
            "BOS ASK A N09 B N23 BADGE A PICK B WHY SIZE EOS",
        )
        self.assertTrue(np.all(rows[:, b.PICK] == b.ID["PICK"]))
        np.testing.assert_array_equal(rows[:, b.PICK + 1], [b.B, b.B, b.A, b.B])
        np.testing.assert_array_equal(rows[:, 11], [b.ID["SIZE"]] * 2 + [b.ID["BADGE"]] * 2)

    def test_no_future_information(self):
        other = self.rows.copy()
        other[:, b.PICK + 1 :] = b.ID["BLANK"]
        x = b.run(self.w, self.rows)[0]
        y = b.run(self.w, other)[0]
        np.testing.assert_allclose(x[:, : b.PICK + 1], y[:, : b.PICK + 1], atol=1e-12)
        self.assertGreater(np.max(abs(x[:, b.PICK + 1 :] - y[:, b.PICK + 1 :])), 0.01)

    def test_all_heads_restore_donor_at_pick(self):
        data = self.rows[:, : b.PICK + 1]
        z, h, _ = b.run(self.w, data)
        patch = (slice(None), h[::-1, :, b.PICK])
        swap = b.run(self.w, data, patch)[0]
        np.testing.assert_allclose(swap[:, b.PICK], z[::-1, b.PICK], atol=1e-12)
        np.testing.assert_allclose(swap[:, : b.PICK], z[:, : b.PICK], atol=1e-12)

    def test_sft_loss_only_scores_completion(self):
        logits = b.run(self.w, self.rows[:, :-1])[0]
        p = b.softmax(logits)
        expected = np.mean(
            [
                -np.log(p[i, t, row[t + 1]])
                for i, row in enumerate(self.rows)
                for t in range(b.PICK, len(row) - 1)
            ]
        )
        self.assertAlmostEqual(expected, b.ce(self.w, self.rows, b.PICK)[0], places=11)

    def test_all_weight_gradients(self):
        _, grad = b.ce(self.w, self.rows, b.PICK)
        eps = 1e-6
        for key, w in self.w.items():
            direction = self.rng.normal(size=w.shape)
            direction /= np.linalg.norm(direction)

            plus = {**self.w, key: w + eps * direction}
            minus = {**self.w, key: w - eps * direction}
            numeric = b.ce(plus, self.rows, b.PICK)[0] - b.ce(minus, self.rows, b.PICK)[0]
            numeric /= 2 * eps
            self.assertAlmostEqual(numeric, (direction * grad[key]).sum(), places=6, msg=key)

    def test_minibatch_learning(self):
        rows = b.sample(self.rng, self.train, 8, "REC", 0.5)
        update = b.adam(self.w)
        initial = b.ce(self.w, rows, 0)[0]
        for _ in range(60):
            loss, g = b.ce(self.w, rows, 0)
            update(g, 0.006)
        self.assertLess(loss, 0.5 * initial)

    def test_grpo_clipping_and_kl_gradient(self):
        z = np.array([[1.1, -1.0], [0.08, -0.04], [-1.0, 0.8]])
        old = np.full((3, 2), 0.5)
        ref = np.array([[0.4, 0.6], [0.72, 0.28], [0.25, 0.75]])
        acts = np.tile([0, 1, 0, 1], (3, 1))
        adv = np.tile([1.0, -1.0, 1.0, -1.0], (3, 1))
        _, grad = b.policy_loss(z, old, ref, acts, adv)
        eps = 1e-6
        for idx in np.ndindex(z.shape):
            dz = np.zeros_like(z)
            dz[idx] = eps
            plus = b.policy_loss(z + dz, old, ref, acts, adv)[0]
            minus = b.policy_loss(z - dz, old, ref, acts, adv)[0]
            self.assertAlmostEqual((plus - minus) / (2 * eps), grad[idx], places=7)
        # Both selected actions clipped on row 0. No update without KL.
        plain = b.policy_loss(z, old, ref, acts, adv, beta=0)[1]
        np.testing.assert_allclose(plain[0], 0.0)
        self.assertLess(plain[1, 0], 0.0)
        self.assertGreater(plain[1, 1], 0.0)
        loss, g = b.policy_loss(z, old, b.softmax(z), acts, adv * 0.0)
        self.assertEqual(loss, 0.0)
        np.testing.assert_allclose(g, 0.0)


if __name__ == "__main__":
    unittest.main()
