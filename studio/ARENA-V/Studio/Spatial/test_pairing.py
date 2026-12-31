"""Small caption-matching counterexamples for Pairing.md. No model or data files."""
from fractions import Fraction
from itertools import product
from math import comb

# Rows and columns both mean red-left, then blue-left.
U = ((-6, -10), (-10, -6))
V = ((-3, -13), (-7, -9))


def decisions(table):
    """Correct-minus-foil row margins, signed average D and column term A."""
    (p, q), (r, s) = table
    rows = (p - q, s - r)
    return rows, Fraction(p + s - q - r, 2), Fraction(p + r - q - s, 2)


def contrasts(left, right):
    """Recover B,H directly in the original coordinates y, mention m, direction d."""
    b, h = 0, 0
    for y, m, d in product((1, -1), repeat=3):
        table = left if d == 1 else right
        t = m * d
        value = table[int(y == -1)][int(t == -1)]
        b += y * m * d * value
        h += y * m * value
    return Fraction(b, 4), Fraction(h, 4)


def tally(panel):
    """Return wins among all row decisions, left pairs, right pairs, joint wins."""
    correct = left = right = both = 0
    for first, second in panel:
        x = decisions(first)[0]
        y = decisions(second)[0]
        correct += sum(m > 0 for m in x + y)
        left += min(x) > 0
        right += min(y) > 0
        both += min(x + y) > 0
    return correct, left, right, both


def panel(n, l, r, k):
    """Realize k joint pairs at fixed marginal counts l,r and the same B,H."""
    if not (0 <= l <= n and 0 <= r <= n and max(0, l + r - n) <= k <= min(l, r)):
        raise ValueError('infeasible pairing')
    return [(U, U)]*k + [(U, V)]*(l-k) + [(V, U)]*(r-k) + [(V, V)]*(n-l-r+k)


def average(a, b):
    return tuple(tuple(Fraction(x+y, 2) for x, y in zip(s, t)) for s, t in zip(a, b))


def verify():
    assert decisions(U) == ((4, 4), 4, 0)
    assert decisions(V) == ((10, -2), 4, 6)
    assert decisions(average(U, V)) == ((7, 1), 4, 3)
    # Include ties, negative means and both signs of the column term.
    for p, q, r, s in product(range(-4, 1), repeat=4):
        t = ((p, q), (r, s))
        margins, d, a = decisions(t)
        assert margins == (d + a, d - a)
        assert (min(margins) > 0) == (d > abs(a))
        assert (p + s > q + r) == (d > 0)
        b, h = contrasts(t, V)
        assert b + h == d and b - h == 4
    for k in range(9):
        scenes = panel(16, 8, 8, k)
        assert tally(scenes) == (48, 8, 8, k)
        assert all(contrasts(a, b) == (4, 0) for a, b in scenes)
        for arm in zip(*scenes):
            assert arm.count(U) == arm.count(V) == 8
    for l, r in product(range(8), repeat=2):
        for k in range(8):
            feasible = max(0, l+r-7) <= k <= min(l, r)
            try:
                counts = tally(panel(7, l, r, k))
            except ValueError:
                assert not feasible
            else:
                assert feasible and counts == (14+l+r, l, r, k)
    # Probability of the overlap under the optional exchangeable independence null.
    pmf = [Fraction(comb(8, k)*comb(8, 8-k), comb(16, 8)) for k in range(9)]
    assert sum(pmf) == 1 and pmf[0] == pmf[-1] == Fraction(1, 12870)
    assert sum(k*p for k, p in enumerate(pmf)) == 4


if __name__ == '__main__':
    verify()
    print('Synthetic checks passed. Counts are individual, left pair, right pair, all four.')
    for overlap in (0, 4, 8):
        print('Overlap', overlap, tally(panel(16, 8, 8, overlap)))
    print('Margins after averaging the two score tables', *decisions(average(U, V))[0])
