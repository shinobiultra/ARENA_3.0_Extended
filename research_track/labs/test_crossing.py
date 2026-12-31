"""Independent checks for the W49 crossing calculation."""

import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from io import StringIO
from math import pi, sin, sqrt
from statistics import correlation
from unittest.mock import patch

from research_track.labs import crossing


class CrossingTests(unittest.TestCase):
    def test_boundary_ties_stay_with_source(self):
        self.assertEqual(crossing.logits(*crossing.CLEAN), (0.5, -0.5, -2.5, -3.5, -3.5, -2.5))
        for d in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
            self.assertFalse(crossing.crosses(*d))
        self.assertTrue(crossing.crosses(-0.6, 0.8))

    def test_profiles_match_direct_changes_and_target_minus_source(self):
        half = Fraction(1, 2)
        clean = crossing.logits(half, -half)
        for i, j in [(-3, 4), (-4, 3), (3, -4), (4, 3)]:
            dx, dy = Fraction(i, 5), Fraction(j, 5)
            after = crossing.logits(half + dx, -half + dy)
            a, r = crossing.profiles(dx, dy)
            self.assertEqual(a, tuple(after[k] - clean[k] for k in range(2, 6)))
            self.assertEqual(r, (-1, 1, 1, -1))
            self.assertAlmostEqual(correlation(a, r), (dy - dx) / sqrt(2))

    def test_full_circle_and_perpendicular_control(self):
        # A uniformly spaced grid has the same selected arc as the exact angle law.
        n = 2048
        result = crossing.summarize(n)
        self.assertEqual(result["n"], n)
        self.assertEqual(result["crossings"], n // 4)
        self.assertAlmostEqual(result["all"], 0)
        self.assertAlmostEqual(result["control"], 0)
        # Integrate cos(theta) over the arc. Each bin's integral is its midpoint
        # value times 2 sin(pi/n). This checks the finite grid without simulation.
        exact = 2 * sqrt(2) / pi
        finite = exact * (pi / n) / sin(pi / n)
        self.assertAlmostEqual(result["crossed"], finite)
        self.assertAlmostEqual(result["remaining"], -finite / 3)
        self.assertAlmostEqual(crossing.summarize(4)["crossed"], 1.0)

    def test_grid_size(self):
        for size in (0, -4, 7, 4.5):
            with self.assertRaises(ValueError):
                crossing.summarize(size)

    def test_forecast_does_not_run_the_reveal(self):
        with (
            patch("sys.argv", ["crossing"]),
            patch.object(crossing, "summarize") as run,
            redirect_stdout(StringIO()),
        ):
            crossing.main()
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
