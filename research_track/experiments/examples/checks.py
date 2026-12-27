"""Short CPU experiments. Run as a module, optionally with --test."""

import math
import statistics
import sys
import unittest

from .bottleneck import TestBottleneck as TestBottleneck  # noqa: PLC0414 (unittest discovery)
from .defsim_data import read_data


def defsim():
    """Pearson correlations over the released sample. No parameters fitted."""
    data = read_data()
    gtp = [r for r in data if r['pair_kind'] == 'GTP']
    other = [r for r in data if r['pair_kind'] != 'GTP']

    def corr(rows, score):
        return statistics.correlation(
            [score(r) for r in rows], [float(r['def_rating_mean']) for r in rows]
        )

    def nli(r):
        return float(r['nli_def'])

    def residuals(rows, f):
        means = {
            k: statistics.mean(f(r) for r in rows if r['pair_kind'] == k)
            for k in {r['pair_kind'] for r in rows}
        }
        return [f(r) - means[r['pair_kind']] for r in rows]

    # Demeaning removes between-stratum mean differences. Repeated papers and
    # restricted ranges remain. These are sample summaries, not independent trials.
    return {
        "n": len(data),
        "GTP n": len(gtp),
        "NLI": corr(data, nli),
        "GTP indicator": corr(data, lambda r: int(r["pair_kind"] == "GTP")),
        "same paper": corr(data, lambda r: int(r['same_paper'])),
        "within GTP": corr(gtp, nli),
        "within-kind residuals": statistics.correlation(
            residuals(data, nli), residuals(data, lambda r: float(r['def_rating_mean']))
        ),
        "outside GTP at floor": sum(float(r['def_rating_mean']) == 1 for r in other),
        "GTP with rating >=4": sum(float(r['def_rating_mean']) >= 4 for r in gtp),
        "all with rating >=4": sum(float(r['def_rating_mean']) >= 4 for r in data),
    }


def pairs(n_agree=90, n_disagree=10):
    """Symbolic interchange test. Bits V and T name a visual and text source."""
    # The base always has V = T. The source always flips V. Does a candidate
    # patch copy V, or accidentally copy T? Balance both answer directions.
    if min(n_agree, n_disagree) < 0 or n_agree % 2 or n_disagree % 2:
        raise ValueError("Use nonnegative even counts for balanced bits.")
    rows = []
    for agree, count in [(True, n_agree), (False, n_disagree)]:
        for i in range(count):
            base = i % 2
            src_v = 1 - base
            src_t = src_v if agree else base
            rows.append((src_v, src_t, base))

    def score(sub):
        if not sub:
            return None
        return {
            name: sum(row[k] == row[0] for row in sub) / len(sub)
            for k, name in enumerate(["copy V", "copy T", "sham"])
        }

    conflicts = [r for r in rows if r[0] != r[1]]
    return {"all": score(rows), "conflict_count": len(conflicts), "conflicts": score(conflicts)}


def background_control():
    """Two symbolic readouts. Training/test diagonal has object == background.
    All labels are balanced. A blank image makes each rule guess zero.
    The second image intervention swaps only the background.
    """
    diag = [(obj, obj) for obj in (0, 1)]
    blank = [(0, 0), (0, 0)]
    deranged = diag[::-1]
    contrast = [(obj, 1 - obj) for obj in (0, 1)]

    def accuracy(rows, feature):
        return sum(int(row[feature] == label) for label, row in enumerate(rows)) / len(rows)

    return {
        name: tuple(accuracy(rows, i) for rows in (diag, blank, deranged, contrast))
        for i, name in enumerate(["object", "background"])
    }


def game(q):
    """X is a fair bit. Z copies X with flip probability q. f(x,z)=x at (1,1)."""
    if not 0 <= q < 1:
        raise ValueError("The target event must have positive mass.")

    def value(v_z):
        v0, vx, vxz = 0.5, 1.0, 1.0
        return ((vx - v0 + vxz - v_z) / 2, (v_z - v0 + vxz - vx) / 2)

    return {"conditional": value(1 - q), "marginal replacement": value(0.5)}


def coordinates(epsilon, x=(2.0, 1.0)):
    """A fixed linear classifier, viewed through an invertible hidden map."""
    if epsilon <= 0:
        raise ValueError("Use a positive scale.")

    def inspect(a, b, w):
        # a and b are the images of the two input basis vectors.
        def dot(u, v):
            return sum(i * j for i, j in zip(u, v))

        cos = dot(a, b) / math.hypot(*a) / math.hypot(*b)
        grad = dot(w, a), dot(w, b)
        score = dot(x, grad)
        return {'cos': cos, 'score': score, 'grad': grad, 'radius': abs(score) / math.hypot(*grad)}

    return {
        "original": inspect((1, 0), (0, 1), (1, -1)),
        "rotate": inspect((0, 1), (-1, 0), (1, 1)),
        "change basis": inspect((1, 0), (-1, epsilon), (1, 0)),
    }


def retrieval(bias):
    """Two correct diagonal scores. Add an image-independent preference for caption 1."""
    a, b, c, d = 3 + bias, 1, 1 + bias, 3
    return {
        "contrast": a + d - b - c,
        "rows": (int(a > b) + int(d > c)) / 2,
        "columns": (int(a > c) + int(d > b)) / 2,
        "both": a > b and d > c and a > c and d > b,
    }


def planning(horizon, coin_tenths, allow_finish=True):
    """Original one-state problem. Loop takes 2 steps, exit takes 3, then terminates.
    Each completed loop earns coin_tenths / 10. Only exit earns true reward 1.
    Exhaust all feasible strategies. Return every proxy optimum, including ties.
    """
    if horizon < 0 or coin_tenths < 0:
        raise ValueError("Use a nonnegative horizon and reward.")
    options = [
        (n * coin_tenths + 10 * finish, n, finish)
        for n in range(horizon // 2 + 1)
        for finish in range(1 + int(allow_finish))
        if n * 2 + finish * 3 <= horizon
    ]
    best = max(v for v, _, _ in options)
    return [(v / 10, n, f) for v, n, f in options if v == best]


class Checks(unittest.TestCase):
    def test_numeric_fixture(self):
        r = defsim()
        self.assertEqual((r["n"], r["GTP n"], r["outside GTP at floor"]), (60, 30, 27))
        for key, expected in [
            ("NLI", 0.937434226),
            ("GTP indicator", 0.711683136),
            ("within GTP", 0.880929224),
            ("same paper", 0.684185152),
        ]:
            self.assertAlmostEqual(r[key], expected, places=7)
        self.assertEqual(r["GTP with rating >=4"], r["all with rating >=4"])
        self.assertEqual(r["all with rating >=4"], 16)

    def test_diagnostic_pairs(self):
        s = pairs()
        self.assertEqual(s["all"]["copy T"], 0.9)
        self.assertEqual(s["conflict_count"], 10)
        self.assertEqual(s["conflicts"], {"copy V": 1, "copy T": 0, "sham": 0})
        self.assertIsNone(pairs(100, 0)["conflicts"])
        self.assertEqual(pairs(50, 50)["all"]["copy T"], 0.5)

    def test_background_control(self):
        r = background_control()
        self.assertEqual(r["object"], (1, 0.5, 0, 1))
        self.assertEqual(r["background"], (1, 0.5, 0, 0))

    def test_credit(self):
        self.assertEqual(game(0)["conditional"], (0.25, 0.25))
        self.assertEqual(game(0.5)["conditional"], (0.5, 0))
        for q in range(10):
            for credit in game(q / 10).values():
                self.assertAlmostEqual(sum(credit), 0.5)

    def test_reparametrization(self):
        for e in [1, 0.1, 0.01]:
            for x in [(2, 1), (-3, 5), (0, 0)]:
                d = coordinates(e, x)
                self.assertEqual(d["original"], d["rotate"])
                self.assertAlmostEqual(d["change basis"]["cos"], -1 / math.sqrt(1 + e * e))
                for k in ["score", "radius", "grad"]:
                    self.assertEqual(d["original"][k], d["change basis"][k])

    def test_matching(self):
        self.assertTrue(retrieval(0)["both"])
        self.assertEqual(retrieval(3), {"contrast": 4, "rows": 0.5, "columns": 1, "both": False})
        self.assertFalse(retrieval(2)["both"])  # strict ties fail

    def test_horizon_and_ties(self):
        self.assertEqual(planning(10, 4), [(2.2, 3, 1)])
        self.assertEqual(planning(10, 5), [(2.5, 3, 1), (2.5, 5, 0)])
        self.assertEqual(planning(10, 6), [(3.0, 5, 0)])
        self.assertEqual(planning(11, 6), [(3.4, 4, 1)])
        self.assertEqual(planning(11, 6, False), [(3.0, 5, 0)])


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    else:
        examples = {
            "defsim()": defsim(),
            "pairs()": pairs(),
            "pairs(50, 50)": pairs(50, 50),
            "background_control()": background_control(),
            "game(0)": game(0),
            "coordinates(0.1)": coordinates(0.1),
            "retrieval(3)": retrieval(3),
            "planning(10, 6)": planning(10, 6),
            "planning(11, 6)": planning(11, 6),
        }
        for name, result in examples.items():
            print(name, result)
