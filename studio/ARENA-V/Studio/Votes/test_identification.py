"""Finite vote-panel counterexamples. Standard library only, no source data."""
from fractions import Fraction as Q
from itertools import product
from math import comb, factorial
from collections import Counter


def likelihood(votes, parity):
    """Probability of this ordered image ballot in the parity mixture."""
    n = len(votes)
    k = sum(votes)
    return sum(Q(comb(7, j), 64) * Q(j, 7)**k * (1 - Q(j, 7))**(n - k)
               for j in range(parity, 8, 2))


def mixtures():
    for parity, expected in enumerate((Q(21, 32), Q(11, 32))):
        support = [(Q(j, 7), Q(comb(7, j), 64)) for j in range(parity, 8, 2)]
        assert sum(w for q, w in support) == 1
        assert sum(w * q for q, w in support) == Q(1, 2)
        assert sum(w for q, w in support if q > Q(1, 2)) == expected
    for m in range(1, 7):
        total = 0
        for votes in product((0, 1), repeat=m):
            a, b = [likelihood(votes, j) for j in (0, 1)]
            assert a == b
            total += a
        assert total == 1
    v = [1] * 7
    delta = likelihood(v, 0) - likelihood(v, 1)
    assert delta == -Q(factorial(7), 64 * 7**7)
    print("All ordered image panels up to six votes agree. Positive-shift gap", Q(5, 16))
    print("Probability difference for seven image endorsements", delta, float(delta))


def coupling():
    votes = sorted(product((0, 1), repeat=5), key=sum)
    assert len(votes) == 32
    assert max(Counter(map(sum, votes)).values()) == 10
    for shift, expected in [(0, (0, 32, 0)), (10, (22, 0, 10)), (22, (10, 0, 22))]:
        images = votes[shift:] + votes[:shift]
        assert Counter(votes) == Counter(images)
        signs = [(sum(y) > sum(x)) - (sum(y) < sum(x)) for x, y in zip(votes, images)]
        assert tuple(signs.count(i) for i in [1, 0, -1]) == expected
        print("Offset", shift, "up/tied/down", expected)
    p = sum(sum(x) < 2 for x in votes) + sum(sum(x) > 2 for x in votes)
    assert Q(p, len(votes)) == Q(11, 16)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the checks.")
    mixtures()
    coupling()
