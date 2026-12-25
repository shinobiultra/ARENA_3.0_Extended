import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from . import badge as b
from .mid_lens import derivatives, experts, hidden, report, tail


class ReadTests(unittest.TestCase):
    def setUp(self):
        self.w = b.initialize(91)
        self.train, self.val, _ = b.splits()

    def test_derivative_with_skip(self):
        r = np.random.default_rng(42)
        h, d = r.normal(size=(2, 25, 24))
        num = (tail(self.w, h + 1e-6 * d) - tail(self.w, h - 1e-6 * d)) / 2e-6
        exact = (derivatives(self.w, h) @ d[..., None])[..., 0]
        np.testing.assert_allclose(num, exact, atol=1e-7)

    def test_aggregate_map(self):
        h, y, conflict = hidden(self.w, self.train[:24])
        flat = h.reshape(-1, 24)
        J = derivatives(self.w, flat).mean(0)
        E, p = experts(self.w, flat, 31)
        np.testing.assert_allclose((E * p[:, None, None]).sum(0), J, atol=1e-9)
        self.assertEqual(len(y), 24 * 4)
        self.assertEqual(conflict.sum(), 24 * 2)

    def test_seven_readers(self):
        with redirect_stdout(StringIO()):
            s = report(self.w, self.train[:32], self.val, 6)
        self.assertEqual(len(s), 7)
        self.assertTrue(all(np.isfinite(v).all() for v in s.values()))
        self.assertEqual(len(s['actual']), 4 * len(self.val))


if __name__ == '__main__':
    unittest.main()
