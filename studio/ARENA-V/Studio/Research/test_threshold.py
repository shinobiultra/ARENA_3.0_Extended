"""Reproduce the threshold defense from the published extract and invented counts.

Run inside Studio/Research or give the path to Studio/Refusal/scorecard.csv.
No model, requests, response text or network access required.
"""
import csv
from collections import Counter
from decimal import Decimal
from fractions import Fraction as F
from itertools import combinations, product
from math import ceil, log, sqrt
from pathlib import Path
import sys


def invert(value, n):
    t = Decimal(value) * 10
    assert t == int(t)
    return [k for k in range(n + 1) if 2 * abs(1000 * k - n * int(t)) <= n]


def ways(n, counts, nested):
    """Make extremal sets of row IDs, one per column."""
    cursor = 0
    cols = []
    for k in counts:
        assert 0 <= k <= n
        cols.append({(cursor + j) % n for j in range(k)})
        if not nested:
            cursor += k
    assert [len(c) for c in cols] == list(counts)
    return cols


def total(cols):
    return sum(len(x ^ y) for x, y in combinations(cols, 2))


def predicted(n, counts):
    m = len(counts)
    q, r = divmod(sum(counts), n)
    lo = sum(abs(y - x) for x, y in combinations(counts, 2))
    hi = (n - r) * q * (m - q) + r * (q + 1) * (m - q - 1)
    return lo, hi


def small_exhaustion():
    # Every possible matrix with four releases and three rows.
    n, m = 3, 4
    values = {}
    for flat in product((0, 1), repeat=n * m):
        rows = [flat[j:j + m] for j in range(0, len(flat), m)]
        counts = tuple(map(sum, zip(*rows)))
        score = sum(sum(r) * (m - sum(r)) for r in rows)
        values.setdefault(counts, set()).add(score)
    assert len(values) == (n + 1) ** m
    for counts, scores in values.items():
        endpoints = min(scores), max(scores)
        assert predicted(n, counts) == endpoints
        assert tuple(total(ways(n, counts, b)) for b in (True, False)) == endpoints


def scorecard(path):
    with open(path, newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    n = 633
    assert len(rows) == 10
    observed = {r['release']: invert(r['refusal'], n) for r in rows}
    assert [key for key, result in observed.items() if not result] == ['orcarouter']
    items = sorted((count, key) for key, counts in observed.items() for count in counts)
    counts, names = zip(*items)
    assert counts == (2, 14, 28, 57, 216, 341, 341, 513, 565)
    assert names == ('Spellbreak', 'Unbound (nokeepai)', 'openuncensored', 'dealignai',
                     'obliteratus', 'atomicchat', 'heretic', 'kitaniai', 'Base Qwen4')
    low, high = (ways(n, counts, nested) for nested in (True, False))
    assert predicted(n, counts) == (total(low), total(high)) == (9318, 11750)
    assert len(low[5] ^ low[6]) == 0 and len(high[5] ^ high[6]) == 584
    assert sum(min(k + l, 2*n - k - l) for k, l in combinations(counts, 2)) == 13164
    loads = [sum(i in c for c in high) for i in range(n)]
    assert Counter(loads) == {3: 455, 4: 178}
    for matrix in low, high:
        disagreements = sum(len(x - y) for x, y in combinations(matrix, 2))
        assert total(matrix) == total(low) + 2 * disagreements
    print('Nine conditional column totals', *counts)
    print('Extremes across 36 pairs', total(low), total(high))
    print('Equal-rate pair at those extremes', len(low[5] ^ low[6]), len(high[5] ^ high[6]))


def repeat_exercise():
    # New fictional card-reader study. These numbers do not describe the releases.
    vals = (1, 0, -1)
    counts = ((112, 31, 16), (31, 279, 39), (16, 39, 70))
    n = sum(map(sum, counts))
    assert n == 633
    samples = [(a, b) for a, row in zip(vals, counts)
               for b, k in zip(vals, row) for _ in range(k)]
    d = sum(F(a + b, 2) for a, b in samples) / n
    h = F(sum(a*b for a, b in samples), n)
    assert (d, h) == (F(34, n), F(150, n))
    for sign in (-1, 1):
        outcomes = [a*b + sign * F(a + b, 2) for a, b in samples]
        assert (min(outcomes), max(outcomes)) == (-1, 2)
        assert sum(outcomes) / n == h + sign * d
    for blocks, expected in ((633, (7, 41)), (211, (0, 4))):
        radius = 3 * sqrt(log(40)/(2*blocks))
        lower = [max(0., (float(h + s*d) - radius)/2) for s in (-1, 1)]
        assert tuple(ceil(n * x) for x in lower) == expected
        print(blocks, 'independent blocks. Radius', round(radius, 6),
              'lower fractions', *(round(x, 6) for x in lower))
    # Verify the cross-product identity with arbitrary joint coupling of
    # the two systems inside each repeat. Repeats are independent.
    for a, b, c in product(range(9), repeat=3):
        if a + b + c > 8:
            continue
        joint = {(1, 1): F(a, 8), (1, 0): F(b, 8),
                 (0, 1): F(c, 8), (0, 0): F(8 - a - b - c, 8)}
        delta = F(b - c, 8)
        cross = sum(w * v * (u - t) * (x - y)
                    for (u, t), w in joint.items() for (x, y), v in joint.items())
        assert cross == delta**2
        for sign in (-1, 1):
            assert (cross + sign * delta) / 2 <= max(sign * delta, 0)
    # A shared scalar with different positive logit slopes.
    shifts = [F(9, 10) - F(3, 4), F(1, 10) - F(1, 4)]
    assert sum(shifts) == 0 and sum(x*x for x in shifts)/2 == F(9, 400)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    source = (Path(sys.argv[1]) if len(sys.argv) > 1
              else Path(__file__).resolve().parents[1] / 'Refusal' / 'scorecard.csv')
    small_exhaustion()
    scorecard(source)
    repeat_exercise()
    print('Threshold defense checks passed.')
