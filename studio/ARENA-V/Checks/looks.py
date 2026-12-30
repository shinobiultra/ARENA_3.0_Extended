from itertools import permutations
from fractions import Fraction
for m, n in [(4, 1), (4, 4)]:
    wins = [max(p[:m]) > max(p[m:]) for p in permutations(range(m+n))]
    assert Fraction(sum(wins), len(wins)) == Fraction(m, m+n)
